#!/usr/bin/env python3
"""Pure-stdlib Guard-Mutation CI Gate for `physproof-forge/guards/`.

Adapted from the single-guard mutation verification discipline: positive tests
alone cannot catch an accidental deletion or weakening of a fail-closed
anti-Goodhart, SPDX, receipt, or kernel-pinning check.

How it works (never mutates the repository working tree):
  1. Stages a clean read-only mirror of `guards/`, `tests/`, `control/`,
     `wave2/`, and `pyproject.toml` into an isolated temporary workspace and
     verifies every cataloged positive and negative test passes unmodified.
  2. For each cataloged `GuardMutant`:
       - verifies `anchor` matches **exactly once** in the target guard file
         (failing loud on stale or ambiguous anchors);
       - applies the single weakening replacement inside a fresh temp copy;
       - compiles the mutated file with `py_compile` (preventing syntax errors
         from masquerading as mutant kills);
       - runs `positive_test`, which has to call the mutated function, and asserts
         it **STILL PASSES** (proving valid inputs are not broken by an
         accidental crash/import failure);
       - runs `negative_test` and asserts it **FAILS** (proving the negative
         control genuinely kills the weakened guard).
  3. Exits `0` only on a **100% kill rate** with zero broken positive controls.

Zero third-party dependencies (Python >= 3.10 standard library only).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence


@dataclass(frozen=True)
class GuardMutant:
    mutant_id: str
    rel_path: str
    anchor: str
    replacement: str
    positive_test: str
    negative_test: str
    description: str


GUARD_MUTANTS: tuple[GuardMutant, ...] = (
    # --- guards/rsi_guard.py ---
    GuardMutant(
        mutant_id="rsi_path_traversal_dotdot_disabled",
        rel_path="guards/rsi_guard.py",
        anchor='    if ".." in norm.split("/"):\n        return True',
        replacement='    if False and ".." in norm.split("/"):\n        return True',
        positive_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_mutable_target_paths_allowed",
        negative_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_path_traversal_and_case_folded_quarantine",
        description="Disables '..' path-traversal fail-closed quarantine check",
    ),
    GuardMutant(
        mutant_id="rsi_immutable_exact_disabled",
        rel_path="guards/rsi_guard.py",
        anchor="    if norm_ci in IMMUTABLE_EXACT_PATHS_LOWER:\n        return True",
        replacement="    if False and norm_ci in IMMUTABLE_EXACT_PATHS_LOWER:\n        return True",
        positive_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_mutable_target_paths_allowed",
        negative_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_quarantined_paths_rejected",
        description="Disables case-insensitive IMMUTABLE_EXACT_PATHS quarantine check",
    ),
    GuardMutant(
        mutant_id="rsi_immutable_prefix_disabled",
        rel_path="guards/rsi_guard.py",
        anchor="    if any(norm_ci.startswith(pref) for pref in IMMUTABLE_PREFIXES_LOWER):\n        return True",
        replacement="    if False and any(norm_ci.startswith(pref) for pref in IMMUTABLE_PREFIXES_LOWER):\n        return True",
        positive_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_mutable_target_paths_allowed",
        negative_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_quarantined_paths_rejected",
        description="Disables case-insensitive prefix-based IMMUTABLE_PREFIXES quarantine check",
    ),
    GuardMutant(
        mutant_id="rsi_gap_correctness_re_disabled",
        rel_path="guards/rsi_guard.py",
        anchor="    if GAP_CORRECTNESS_RE.match(norm):\n        return True",
        replacement="    if False and GAP_CORRECTNESS_RE.match(norm):\n        return True",
        positive_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_mutable_target_paths_allowed",
        negative_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_quarantined_paths_rejected",
        description="Disables 10-file GapCorrectness* quarantine regex",
    ),
    GuardMutant(
        mutant_id="rsi_theory_cert_allowlist_disabled",
        rel_path="guards/rsi_guard.py",
        anchor="    return bool(THEORY_CERT_ALLOWLIST_RE.match(norm))",
        replacement="    return True",
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_theory_cert_path",
        negative_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_positive_theory_certs_write_allowlist",
        description="Weakens positive TheoryCerts/<TheoryId>/ write-allowlist",
    ),
    GuardMutant(
        mutant_id="rsi_anon_instance_cone_disabled",
        rel_path="guards/rsi_guard.py",
        anchor="                + anon_instances_by_ref.get(ref, [])",
        replacement="                + []",
        positive_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_proof_body_refactor_preserves_pin",
        negative_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_anonymous_instance_mutation_fails_closed",
        description="Drops anonymous typeclass instances from transitive cone BFS",
    ),
    GuardMutant(
        mutant_id="rsi_syntax_seeding_disabled",
        rel_path="guards/rsi_guard.py",
        anchor="    for sd in syntax_decls:",
        replacement="    for sd in ():",
        positive_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_proof_body_refactor_preserves_pin",
        negative_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_macro_notation_elab_mutation_fails_closed",
        description="Drops macro/notation/elab declarations from transitive cone pin",
    ),
    GuardMutant(
        mutant_id="rsi_pin_schema_check_disabled",
        rel_path="guards/rsi_guard.py",
        anchor='    if pin.get("schema") != PIN_SCHEMA_VERSION:',
        replacement='    if False and pin.get("schema") != PIN_SCHEMA_VERSION:',
        positive_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_proof_body_refactor_preserves_pin",
        negative_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_pin_schema_mismatch_and_custom_project_prefix",
        description="Disables pin schema version check in rsi_guard.verify_pin",
    ),
    GuardMutant(
        mutant_id="rsi_prelude_header_check_disabled",
        rel_path="guards/rsi_guard.py",
        anchor='    if PRELUDE_HEADER_RE.search(clean.replace("«", "").replace("»", "")):',
        replacement='    if False and PRELUDE_HEADER_RE.search(clean.replace("«", "").replace("»", "")):',
        positive_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_proof_body_refactor_preserves_pin",
        negative_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_prelude_header_injection_fails_closed",
        description="Disables fail-closed empty-environment prelude header rejection (lean4#17202) in rsi_guard",
    ),
    # --- guards/ndjson_pin.py ---
    GuardMutant(
        mutant_id="ndjson_axiom_check_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="    bad_axioms = sorted(a for a in axioms_used if a not in allowed_axioms)",
        replacement="    bad_axioms = []",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_sorry_and_custom_axiom_rejected",
        description="Disables unauthorized axiom check in kernel NDJSON closure",
    ),
    GuardMutant(
        mutant_id="ndjson_unsafe_check_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor='    if unsafe_decls:\n        violations.append(f"unsafe_declarations_reached: {sorted(unsafe_decls)}")',
        replacement='    if False and unsafe_decls:\n        violations.append(f"unsafe_declarations_reached: {sorted(unsafe_decls)}")',
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_unsafe_and_partial_defs_rejected",
        description="Disables unsafe declaration check in kernel NDJSON closure",
    ),
    GuardMutant(
        mutant_id="ndjson_partial_check_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor='    if partial_decls:\n        violations.append(f"partial_definitions_reached: {sorted(partial_decls)}")',
        replacement='    if False and partial_decls:\n        violations.append(f"partial_definitions_reached: {sorted(partial_decls)}")',
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_unsafe_and_partial_defs_rejected",
        description="Disables partial definition check in kernel NDJSON closure",
    ),
    GuardMutant(
        mutant_id="ndjson_opaque_check_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="    bad_opaques = sorted(o for o in opaques_used if o not in allowed_opaques)",
        replacement="    bad_opaques = []",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_unauthorized_opaque_rejected",
        description="Disables unauthorized opaque constant check in kernel NDJSON closure",
    ),
    GuardMutant(
        mutant_id="ndjson_origin_allowlist_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="    if allowed_statement_prefixes:",
        replacement="    if False and allowed_statement_prefixes:",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_statement_origin_separation_fails_closed",
        description="Disables statement-origin allowlist separation on kernel type_cone",
    ),
    GuardMutant(
        mutant_id="ndjson_def_value_hash_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor='            vh = hasher.expr_hash(cpayload["value"])\n            ddigest = _sha256_bytes(',
        replacement='            vh = b"0" * 32\n            ddigest = _sha256_bytes(',
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_upstream_helper_def_body_mutation_fails_closed",
        description="Drops helper def value digest from kernel type_cone hash",
    ),
    GuardMutant(
        mutant_id="ndjson_rec_rule_hash_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor='                        _len_prefixed(b"RS", rule_parts),',
        replacement='                        _len_prefixed(b"RS", []),',
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_forged_recursor_rule_fails_closed",
        description="Drops inductive recursor rules from kernel type_cone hash",
    ),
    GuardMutant(
        mutant_id="ndjson_def_target_value_hash_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor='        target_val_hash = hasher.expr_hash(target["value"])',
        replacement='        target_val_hash = b"0" * 32',
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_pinned_def_target_body_mutation_and_mdata_fails_closed",
        description="Drops target value digest when pinning a computational def target",
    ),
    GuardMutant(
        mutant_id="ndjson_zero_axiom_quot_check_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor='    if max_quots is not None and len(quots_used) > max_quots:\n        violations.append(f"quot_declarations_reached: {sorted(quots_used)}")',
        replacement='    if False and max_quots is not None and len(quots_used) > max_quots:\n        violations.append(f"quot_declarations_reached: {sorted(quots_used)}")',
        positive_test="tests.test_ndjson_pin_zero_axiom.TestNdjsonPinZeroAxiom.test_positive_cic0_pure_control",
        negative_test="tests.test_ndjson_pin_zero_axiom.TestNdjsonPinZeroAxiom.test_negative_3_quot_only_closure_rejected_in_zero_axiom",
        description="Disables zero_axiom max_quots == 0 gate in kernel NDJSON closure",
    ),
    GuardMutant(
        mutant_id="ndjson_zero_axiom_opaque_check_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor='    if max_opaques is not None and len(opaques_used) > max_opaques:\n        violations.append(\n            f"opaque_count_exceeds_limit: {sorted(opaques_used)} (max_opaques={max_opaques})"\n        )',
        replacement='    if False and max_opaques is not None and len(opaques_used) > max_opaques:\n        violations.append(\n            f"opaque_count_exceeds_limit: {sorted(opaques_used)} (max_opaques={max_opaques})"\n        )',
        positive_test="tests.test_ndjson_pin_zero_axiom.TestNdjsonPinZeroAxiom.test_positive_cic0_pure_control",
        negative_test="tests.test_ndjson_pin_zero_axiom.TestNdjsonPinZeroAxiom.test_negative_4_string_internal_append_opaque_rejected_in_zero_axiom",
        description="Disables zero_axiom max_opaques == 0 gate in kernel NDJSON closure",
    ),
    GuardMutant(
        mutant_id="ndjson_zero_axiom_target_proof_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor='    if require_target_is_proof and target_kind != "thm":\n        violations.append(f"target_not_proof: kind={target_kind!r} (expected \'thm\')")',
        replacement='    if False and require_target_is_proof and target_kind != "thm":\n        violations.append(f"target_not_proof: kind={target_kind!r} (expected \'thm\')")',
        positive_test="tests.test_ndjson_pin_zero_axiom.TestNdjsonPinZeroAxiom.test_positive_cic0_pure_control",
        negative_test="tests.test_ndjson_pin_zero_axiom.TestNdjsonPinZeroAxiom.test_negative_2_def_non_proof_target_rejected_in_zero_axiom",
        description="Disables zero_axiom require_target_is_proof (thm-only) gate in kernel NDJSON closure",
    ),
    GuardMutant(
        mutant_id="ndjson_96_single_kind_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="        rec_kind = _validate_single_kind_record(obj, lineno)",
        replacement="        rec_kind = next(iter(NDJSON_RECORD_KIND_KEYS.intersection(obj.keys())))",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_nanoda_96_multi_kind_and_extra_keys_rejected",
        description="Disables nanoda_lib#96 multi-kind NDJSON single-record enforcement",
    ),
    GuardMutant(
        mutant_id="ndjson_17202_bool_poly_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="        if bool_17202_bad:",
        replacement="        if False and bool_17202_bad:",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_lean4_17202_universe_polymorphic_bool_rejected",
        description="Disables lean4#17202 universe-polymorphic Bool/Bool.true guard",
    ),
    GuardMutant(
        mutant_id="ndjson_95_ctor_return_level_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="                if ret_level_bad:",
        replacement="                if False and ret_level_bad:",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_nanoda_95_imax_zero_u_ctor_return_rejected",
        description="Disables nanoda_lib#95 imax 0 u constructor return level guard",
    ),
    GuardMutant(
        mutant_id="ndjson_100_inductive_inductive_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="            _check_inductive_inductive_block(",
        replacement="            if False: _check_inductive_inductive_block(",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_nanoda_100_inductive_inductive_mutual_rejected",
        description="Disables nanoda_lib#100 inductive-inductive mutual block guard",
    ),
    GuardMutant(
        mutant_id="ndjson_101_self_nested_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="                _check_ctor_self_nested(",
        replacement="                if False: _check_ctor_self_nested(",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_nanoda_101_self_nested_inductive_rejected",
        description="Disables nanoda_lib#101 self-nested inductive guard",
    ),
    GuardMutant(
        mutant_id="ndjson_102_indexed_proj_disabled",
        rel_path="guards/ndjson_pin.py",
        anchor="        if num_idx != 0 or ctors_len != 1 or is_mut or not isinstance(idx, int) or idx < 0 or idx >= n_fields:",
        replacement="        if False and (num_idx != 0 or ctors_len != 1 or is_mut or not isinstance(idx, int) or idx < 0 or idx >= n_fields):",
        positive_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_proof_body_refactor_and_id_renumbering_preserves_pin",
        negative_test="tests.test_ndjson_pin.TestNdjsonKernelPin.test_nanoda_102_indexed_single_ctor_proj_rejected",
        description="Disables nanoda_lib#102 indexed 1-constructor Expr::Proj guard",
    ),
    # --- forge/autophysis_stream.py ---
    GuardMutant(
        mutant_id="autophysis_stream_pii_guard_disabled",
        rel_path="forge/autophysis_stream.py",
        anchor='    assert_zero_pii(serialized, context="autophysis_stream_payload")',
        replacement='    _ = serialized  # mutant: pii guard disabled',
        positive_test="tests.test_autophysis_stream.TestAutophysisStream.test_positive_dry_run_payload_and_cli",
        negative_test="tests.test_autophysis_stream.TestAutophysisStream.test_negative_pii_and_missing_link_rejected",
        description="Disables zero-PII pre-flight scrub in forge/autophysis_stream.py",
    ),
    # --- guards/spdx_audit.py ---
    GuardMutant(
        mutant_id="spdx_root_deps_check_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="    if root_deps != []:",
        replacement="    if False and root_deps != []:",
        positive_test="tests.test_spdx_audit.TestSpdxAudit.test_repo_pyproject_passes",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_nonempty_root_deps_rejected",
        description="Disables zero-dependency root [project].dependencies check",
    ),
    GuardMutant(
        mutant_id="spdx_banned_pkg_check_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="            if cname in BANNED_PACKAGES:",
        replacement="            if False and cname in BANNED_PACKAGES:",
        positive_test="tests.test_spdx_audit.TestSpdxAudit.test_repo_pyproject_passes",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_banned_packages_and_candl_collision_rejected",
        description="Disables BANNED_PACKAGES / candl naming-collision check",
    ),
    GuardMutant(
        mutant_id="spdx_dep_groups_banned_pkg_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="                if isinstance(spec, str) and _canonical_pkg_name(spec) in BANNED_PACKAGES:",
        replacement="                if False and isinstance(spec, str) and _canonical_pkg_name(spec) in BANNED_PACKAGES:",
        positive_test="tests.test_spdx_audit.TestSpdxAudit.test_repo_pyproject_passes",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_build_requires_dep_groups_and_github_dir_firewall",
        description="Disables PEP 735 dependency-groups BANNED_PACKAGES check",
    ),
    GuardMutant(
        mutant_id="spdx_source_firewall_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="        for label, rx in FORBIDDEN_CODE_PATTERNS:",
        replacement="        for label, rx in ():",
        positive_test="tests.test_spdx_audit.TestSpdxAudit.test_repo_source_tree_passes",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_forbidden_source_patterns_and_pii_rejected",
        description="Disables static source-code SPDX/copyleft/supply-chain firewall",
    ),
    GuardMutant(
        mutant_id="spdx_github_dir_pii_scan_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="    if gh_dir.is_dir():",
        replacement="    if False and gh_dir.is_dir():",
        positive_test="tests.test_spdx_audit.TestSpdxAudit.test_repo_source_tree_passes",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_build_requires_dep_groups_and_github_dir_firewall",
        description="Disables .github/ workflow YAML zero-PII & local-path scan",
    ),
    GuardMutant(
        mutant_id="spdx_dist_info_copyleft_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="    elif has_copyleft_files:",
        replacement="    elif False and has_copyleft_files:",
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_spdx_dist",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_classify_dist_rejects_blank_or_lying_gpl_dist_info",
        description="Disables .dist-info LICENSE copyleft/lying-metadata detection",
    ),
    GuardMutant(
        mutant_id="spdx_dataset_hard_block_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="    if HARD_BLOCKED_DATASET_RE.search(ref_text):\n        tiers.append(SPDX_TIER_HARD_BLOCKED)",
        replacement="    if False and HARD_BLOCKED_DATASET_RE.search(ref_text):\n        tiers.append(SPDX_TIER_HARD_BLOCKED)",
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_spdx_dataset",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_g0_spdx_dataset_firewall_allows_clean_lanes_and_blocks_mutants",
        description="Disables hard-blocked non-permissive dataset classifier",
    ),
    GuardMutant(
        mutant_id="spdx_registry_tier_downgrade_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="    if known_tier is not None and _SPDX_TIER_STRICTNESS[known_tier] > _SPDX_TIER_STRICTNESS[declared_tier]:\n        return known_tier",
        replacement="    if False and known_tier is not None and _SPDX_TIER_STRICTNESS[known_tier] > _SPDX_TIER_STRICTNESS[declared_tier]:\n        return known_tier",
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_spdx_dataset",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_lying_cc0_laundering_of_known_cc_by_4_or_mit_dataset_rejected",
        description="Allows lying CC0 declaration to downgrade known registry dataset tier",
    ),
    GuardMutant(
        mutant_id="spdx_surface_raw_archive_disabled",
        rel_path="guards/spdx_audit.py",
        anchor='            if p.suffix.lower() in RAW_ARCHIVE_EXTENSIONS or lower_name.endswith(".tar.gz"):',
        replacement='            if False and (p.suffix.lower() in RAW_ARCHIVE_EXTENSIONS or lower_name.endswith(".tar.gz")):',
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_spdx_surface",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_zero_byte_surface_scanner_kills_planted_license_archive_and_pii_mutants",
        description="Disables raw archive extension block on CC0/R2 surfaces",
    ),
    GuardMutant(
        mutant_id="spdx_lean_cleanroom_cc_by_4_anc_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="        for label, rx in FORBIDDEN_LEAN_CLEANROOM_PATTERNS:",
        replacement="        for label, rx in ():",
        positive_test="tests.test_spdx_audit.TestSpdxAudit.test_repo_source_tree_passes",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_cc_by_4_code_header_and_arxiv_2612_15100_anc_cell_probe_rejected",
        description="Disables clean-room .lean CC-BY-4.0 / arXiv:2612.15100 anc/ cell-probe provenance check",
    ),
    GuardMutant(
        mutant_id="spdx_surface_arxiv_anc_disabled",
        rel_path="guards/spdx_audit.py",
        anchor="        m_anc = ARXIV_ANC_CELL_PROBE_RE.search(txt)",
        replacement="        m_anc = None",
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_spdx_surface",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_cc_by_4_code_header_and_arxiv_2612_15100_anc_cell_probe_rejected",
        description="Disables arXiv:2612.15100 anc/ cell-probe provenance check in audit_zero_byte_surface",
    ),
    GuardMutant(
        mutant_id="spdx_source_claude_skip_disabled",
        rel_path="guards/spdx_audit.py",
        anchor='        ".git",\n        ".claude",\n        ".venv",',
        replacement='        ".git",\n        ".venv",',
        positive_test="tests.test_spdx_audit.TestSpdxAudit.test_non_claude_sibling_dir_still_enforced_fail_closed",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_claude_worktrees_skipped_across_source_and_surface_walks",
        description="Removes .claude worktree directory from audit_source_tree skip_dirs",
    ),
    GuardMutant(
        mutant_id="spdx_surface_claude_skip_disabled",
        rel_path="guards/spdx_audit.py",
        anchor='    skip_dirs = {".git", ".claude", ".lake", "__pycache__", "node_modules", ".venv", "venv", "target"}',
        replacement='    skip_dirs = {".git", ".lake", "__pycache__", "node_modules", ".venv", "venv", "target"}',
        positive_test="tests.test_spdx_audit.TestSpdxAudit.test_non_claude_sibling_dir_still_enforced_fail_closed",
        negative_test="tests.test_spdx_audit.TestSpdxAudit.test_claude_worktrees_skipped_across_source_and_surface_walks",
        description="Removes .claude worktree directory from audit_zero_byte_surface skip_dirs",
    ),
    # --- campaigns/colab_runner.py ---
    GuardMutant(
        mutant_id="lane_b_sibling_stop_guard_disabled",
        rel_path="campaigns/colab_runner.py",
        anchor="    if is_protected_sibling_session(clean):",
        replacement="    if False and is_protected_sibling_session(clean):",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_own_session_may_be_stopped",
        negative_test="tests.test_colab_runner.TestLaneBCircuitBreakersAndRouting.test_sibling_session_preservation_fail_closed",
        description="Disables fail-closed protected sibling Colab session stop guard",
    ),
    GuardMutant(
        mutant_id="lane_b_fp64_sku_lock_disabled",
        rel_path="campaigns/colab_runner.py",
        anchor="        if sku_spec.is_accelerator and not sku_spec.fp64_allowed:",
        replacement="        if False and sku_spec.is_accelerator and not sku_spec.fp64_allowed:",
        positive_test="tests.test_colab_runner.TestLaneBCircuitBreakersAndRouting.test_valid_preflight_passes_cpu_l4_and_fp64_a100_h100",
        negative_test="tests.test_colab_runner.TestLaneBCircuitBreakersAndRouting.test_fp64_misroute_rejects_t4_l4_g4_tpu_and_non_x64",
        description="Disables FP64 A100/H100-only SKU lock",
    ),
    GuardMutant(
        mutant_id="lane_b_reserve_floor_disabled",
        rel_path="campaigns/colab_runner.py",
        anchor="    if treasury < TREASURY_HARD_RESERVE_FLOOR_CU or proj_treasury < TREASURY_HARD_RESERVE_FLOOR_CU:",
        replacement="    if False and (treasury < TREASURY_HARD_RESERVE_FLOOR_CU or proj_treasury < TREASURY_HARD_RESERVE_FLOOR_CU):",
        positive_test="tests.test_colab_runner.TestLaneBCircuitBreakersAndRouting.test_valid_preflight_passes_cpu_l4_and_fp64_a100_h100",
        negative_test="tests.test_colab_runner.TestLaneBCircuitBreakersAndRouting.test_cu_circuit_breakers_per_run_daily_program_and_reserve_floor",
        description="Disables 3,500.00 CU hard treasury reserve floor breaker",
    ),
    GuardMutant(
        mutant_id="lane_b_runtime_nan_treasury_disabled",
        rel_path="campaigns/colab_runner.py",
        anchor="    if not isinstance(treasury_start_cu, (int, float)) or isinstance(treasury_start_cu, bool) or not math.isfinite(treasury_start_cu) or treasury_start_cu < 0.0:",
        replacement="    if False and (not isinstance(treasury_start_cu, (int, float)) or isinstance(treasury_start_cu, bool) or not math.isfinite(treasury_start_cu) or treasury_start_cu < 0.0):",
        positive_test="tests.test_colab_runner.TestLaneBCircuitBreakersAndRouting.test_runner_dual_layer_teardown_and_runtime_breaker_preserve_siblings",
        negative_test="tests.test_colab_runner.TestLaneBCircuitBreakersAndRouting.test_runtime_breaker_rejects_nan_inf_and_negative_inputs_fail_closed",
        description="Disables fail-closed NaN/inf/negative treasury_start_cu check in check_runtime_budget",
    ),
    GuardMutant(
        mutant_id="quest_append_only_shrink_disabled",
        rel_path="campaigns/quest_publisher.py",
        anchor="        if len(cand_arr) < len(prev_arr):",
        replacement="        if False and len(cand_arr) < len(prev_arr):",
        positive_test="tests.test_quest_publisher.TestQuestPublisher.test_valid_quest_doc_and_append_only_merge",
        negative_test="tests.test_quest_publisher.TestQuestPublisher.test_truncation_or_reordering_rejected_fail_closed",
        description="Disables append-only shrinkage guard on #lab/quest history arrays",
    ),
    GuardMutant(
        mutant_id="lab_v2_unrun_campaign_tier_claimed",
        rel_path="campaigns/omnibus_extractor.py",
        anchor='        c["achieved_etier"] = target if receipt else None',
        replacement='        c["achieved_etier"] = target',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_omnibus_status_of_a_finished_run",
        negative_test="tests.test_omnibus_and_pple.TestOmnibusExtractor.test_synthetic_omnibus_three_shard_emission_and_budgets",
        description="Renders a campaign's target evidence tier as achieved without a run receipt",
    ),
    GuardMutant(
        mutant_id="lab_v2_unmerged_bridge_tier_claimed",
        rel_path="campaigns/omnibus_extractor.py",
        anchor='        b["kernel_checked"] = merged',
        replacement='        b["kernel_checked"] = True',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_omnibus_status_of_a_finished_run",
        negative_test="tests.test_omnibus_and_pple.TestOmnibusExtractor.test_synthetic_omnibus_three_shard_emission_and_budgets",
        description="Labels a measure bridge kernel-checked before its Lean module merges",
    ),
    # --- campaigns/c1_nist_bell.py, c5_qpu_shots.py, c3a_cern_dimuon.py, c3b_hepdata_pyhf.py ---
    GuardMutant(
        mutant_id="c1_0331_blocked_run_disabled",
        rel_path="campaigns/c1_nist_bell.py",
        anchor="    if any(b in norm for b in BLOCKED_RUN_IDS):",
        replacement="    if False and any(b in norm for b in BLOCKED_RUN_IDS):",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c1_run_role",
        negative_test="tests.test_wave2_campaigns.TestC1NistBell.test_quarantine_blocks_0331_and_forbids_0111_bell_claim",
        description="Disables hard block on NIST 03_31 training run",
    ),
    GuardMutant(
        mutant_id="c1_0111_calibration_quarantine_disabled",
        rel_path="campaigns/c1_nist_bell.py",
        anchor='    if for_bell_claim and entry["role"] != "holdout_test":',
        replacement='    if False and for_bell_claim and entry["role"] != "holdout_test":',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c1_run_role",
        negative_test="tests.test_wave2_campaigns.TestC1NistBell.test_quarantine_blocks_0331_and_forbids_0111_bell_claim",
        description="Allows 01_11 calibration run to be certified as a Bell test claim",
    ),
    GuardMutant(
        mutant_id="c1_lhv_admissibility_check_disabled",
        rel_path="campaigns/c1_nist_bell.py",
        anchor="    if not ok:\n        raise ValueError(f\"PEF failed LHV admissibility: max_sum={max_sum} > limit={limit}\")",
        replacement="    if False and not ok:\n        raise ValueError(f\"PEF failed LHV admissibility: max_sum={max_sum} > limit={limit}\")",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c1_holdout",
        negative_test="tests.test_wave2_campaigns.TestC1NistBell.test_lhv_pef_optimization_admissibility_and_fair_coin_negative_control",
        description="Disables exact Fin 16 LHV vertex admissibility check on K=1 Ville holdout",
    ),
    GuardMutant(
        mutant_id="c1_biased_tau_corners_disabled",
        rel_path="campaigns/c1_nist_bell.py",
        anchor="    if len(setting_weights) != 4 or any(w <= 0 for w in setting_weights):\n        raise ValueError(f\"setting_weights must be 4 positive ints, got {setting_weights!r}\")\n\n    if tau_num > 0:\n        corners, q_den = biased_setting_corners(tau_num, tau_den)",
        replacement="    if len(setting_weights) != 4 or any(w <= 0 for w in setting_weights):\n        raise ValueError(f\"setting_weights must be 4 positive ints, got {setting_weights!r}\")\n\n    if False and tau_num > 0:\n        corners, q_den = biased_setting_corners(tau_num, tau_den)",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c1_holdout",
        negative_test="tests.test_wave2_campaigns.TestC1NistBell.test_biased_tau_rejects_tau0_only_pef_and_setting_bias_overflow",
        description="Disables tau > 0 160-corner biased-setting LHV admissibility check",
    ),
    GuardMutant(
        mutant_id="c1_setting_bias_envelope_disabled",
        rel_path="campaigns/c1_nist_bell.py",
        anchor='    if enforce_setting_bias_envelope and tau_num > 0 and emp_bias["max_abs_bias_from_quarter"] > max_allowed_bias + 1e-12:',
        replacement='    if False and enforce_setting_bias_envelope and tau_num > 0 and emp_bias["max_abs_bias_from_quarter"] > max_allowed_bias + 1e-12:',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c1_holdout",
        negative_test="tests.test_wave2_campaigns.TestC1NistBell.test_biased_tau_rejects_tau0_only_pef_and_setting_bias_overflow",
        description="Disables empirical holdout setting-bias envelope check against tau",
    ),
    GuardMutant(
        mutant_id="c5_pdf_only_zenodo_block_disabled",
        rel_path="campaigns/c5_qpu_shots.py",
        anchor="    if zenodo_id in BLOCKED_NON_SHOT_ZENODO_IDS:",
        replacement="    if False and zenodo_id in BLOCKED_NON_SHOT_ZENODO_IDS:",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c5_archive",
        negative_test="tests.test_wave2_campaigns.TestC5QpuShots.test_spdx_and_pdf_only_blocking",
        description="Disables fail-closed rejection of PDF-only non-shot Zenodo records",
    ),
    GuardMutant(
        mutant_id="c5_shot_double_counting_disabled",
        rel_path="campaigns/c5_qpu_shots.py",
        anchor="    if claimed_arm_shots > parent_job_total_shots:",
        replacement="    if False and claimed_arm_shots > parent_job_total_shots:",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c5_archive",
        negative_test="tests.test_wave2_campaigns.TestC5QpuShots.test_shot_deduplication_and_zero_sample_vacuity_fail_closed",
        description="Disables fail-closed rejection of inflated duplicate-receipt shot pooling",
    ),
    GuardMutant(
        mutant_id="c5_zero_sample_choi_psd_vacuity_disabled",
        rel_path="campaigns/c5_qpu_shots.py",
        anchor='            if metrics.get("choi_psd_within_slack") is not None or metrics.get("min_eig_observed") is not None:',
        replacement='            if False and (metrics.get("choi_psd_within_slack") is not None or metrics.get("min_eig_observed") is not None):',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c5_archive",
        negative_test="tests.test_wave2_campaigns.TestC5QpuShots.test_shot_deduplication_and_zero_sample_vacuity_fail_closed",
        description="Allows zero-sample choi_psd_within_slack=True vacuity on Zenodo 23683180",
    ),
    GuardMutant(
        mutant_id="c3a_http_range_ban_disabled",
        rel_path="campaigns/c3a_cern_dimuon.py",
        anchor='    if t in C3A_BANNED_TRANSPORTS or "http" in t:',
        replacement='    if False and (t in C3A_BANNED_TRANSPORTS or "http" in t):',
        positive_test="tests.test_wave2_campaigns.TestC3aAndC3bCollider.test_c3a_gross_vitells_and_poisson_rational_tail",
        negative_test="tests.test_wave2_campaigns.TestC3aAndC3bCollider.test_c3a_transport_and_uv_model_boundaries",
        description="Allows banned HTTP Range transport against CERN Open Data",
    ),
    GuardMutant(
        mutant_id="c3a_poisson_lambda_floor_disabled",
        rel_path="campaigns/c3a_cern_dimuon.py",
        anchor="    num = max(1, math.floor(lam_tot * den))",
        replacement="    num = max(1, int(round(lam_tot * den)))",
        positive_test="tests.test_wave2_campaigns.TestC3aAndC3bCollider.test_c3a_gross_vitells_and_poisson_rational_tail",
        negative_test="tests.test_wave2_campaigns.TestC3aAndC3bCollider.test_c3a_conservative_floor_and_e4_vs_e35_scope_split",
        description="Replaces conservative floor(lam) with anti-conservative round(lam) in Poisson lower tail",
    ),
    GuardMutant(
        mutant_id="c3b_u1_lmu_ltau_hold_disabled",
        rel_path="campaigns/c3b_hepdata_pyhf.py",
        anchor="    if model_id in C3B_HELD_MODELS:",
        replacement="    if False and model_id in C3B_HELD_MODELS:",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c3b_limit",
        negative_test="tests.test_wave2_campaigns.TestC3aAndC3bCollider.test_c3b_g1_human_gate_and_cls_exclusion",
        description="Removes HOLD lock on zero-quark-coupling u1_lmu_ltau in C3b CL_s evaluator",
    ),
    # --- Wave 3: campaigns/c4_jax_cosmology.py & campaigns/c2_lvk_kerr_area.py ---
    GuardMutant(
        mutant_id="c4_banned_package_disabled",
        rel_path="campaigns/c4_jax_cosmology.py",
        anchor="    if cname in BANNED_PACKAGES:",
        replacement="    if False and cname in BANNED_PACKAGES:",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c4_package_and_surface",
        negative_test="tests.test_wave3_campaigns.TestC4JaxCosmology.test_spdx_package_and_surface_firewall",
        description="Disables BANNED_PACKAGES check (candl collision / copyleft packages) in C4",
    ),
    GuardMutant(
        mutant_id="c4_ephemeral_tmp_escape_disabled",
        rel_path="campaigns/c4_jax_cosmology.py",
        anchor='    if tier == SPDX_TIER_SPDX_NULL and target_surface != "ephemeral_tmp":',
        replacement='    if False and tier == SPDX_TIER_SPDX_NULL and target_surface != "ephemeral_tmp":',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c4_package_and_surface",
        negative_test="tests.test_wave3_campaigns.TestC4JaxCosmology.test_spdx_package_and_surface_firewall",
        description="Allows spdx=null cosmology catalogs to escape wiped /tmp onto CC0/R2 surfaces",
    ),
    GuardMutant(
        mutant_id="c4_desi_lya_transpose_disabled",
        rel_path="campaigns/c4_jax_cosmology.py",
        anchor="    if lya_dm <= 3.0 * lya_dh:",
        replacement="    if False and lya_dm <= 3.0 * lya_dh:",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c4_bao_vector_and_ldlt",
        negative_test="tests.test_wave3_campaigns.TestC4JaxCosmology.test_typed_desi_dr2_bao_aligns_swapped_lya_and_kills_transpose_mutant",
        description="Disables DESI DR2 Lya z=2.330 (DH_over_rs, DM_over_rs) transpose firewall",
    ),
    GuardMutant(
        mutant_id="c4_ldlt_psd_check_disabled",
        rel_path="campaigns/c4_jax_cosmology.py",
        anchor="        if dj <= 0:",
        replacement="        if False and dj <= 0:",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c4_bao_vector_and_ldlt",
        negative_test="tests.test_wave3_campaigns.TestC4JaxCosmology.test_rational_ldlt_delta_mzp_ellipsoid_and_prior_reversal",
        description="Disables strict positive-definite pivot check in exact rational LDL^T",
    ),
    GuardMutant(
        mutant_id="c2_full_imr_overlap_disabled",
        rel_path="campaigns/c2_lvk_kerr_area.py",
        anchor="    if gate.inspiral_end_s + gate.post_transient_gap_s >= gate.ringdown_start_s:",
        replacement="    if False and gate.inspiral_end_s + gate.post_transient_gap_s >= gate.ringdown_start_s:",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c2_gate_and_posterior",
        negative_test="tests.test_wave3_campaigns.TestC2LvkKerrArea.test_disjoint_inspiral_ringdown_gate_rejects_full_imr_tautology",
        description="Allows overlapping full-IMR inspiral/ringdown windows through DisjointInspiralRingdownGate",
    ),
    GuardMutant(
        mutant_id="c2_malmquist_blind_region_disabled",
        rel_path="campaigns/c2_lvk_kerr_area.py",
        anchor="        if not math.isfinite(pd) or pd <= 0.0 or pd > 1.0:",
        replacement="        if False and (not math.isfinite(pd) or pd <= 0.0 or pd > 1.0):",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c2_gate_and_posterior",
        negative_test="tests.test_wave3_campaigns.TestC2LvkKerrArea.test_malmquist_reweighting_and_planted_delta_a_negative_mutant",
        description="Disables fail-closed blind-region P_det <= 0 Malmquist selection guard",
    ),
    GuardMutant(
        mutant_id="c2_hawking_area_violation_disabled",
        rel_path="campaigns/c2_lvk_kerr_area.py",
        anchor="    if require_area_theorem_pass and area_violated:",
        replacement="    if False and require_area_theorem_pass and area_violated:",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c2_gate_and_posterior",
        negative_test="tests.test_wave3_campaigns.TestC2LvkKerrArea.test_malmquist_reweighting_and_planted_delta_a_negative_mutant",
        description="Disables fail-closed Hawking area-law violation detector on Delta A < 0 mutants",
    ),
    GuardMutant(
        mutant_id="c2_mixed_mass_frame_guard_disabled",
        rel_path="campaigns/c2_lvk_kerr_area.py",
        anchor='    if len(frames) > 1 or any(f == "detector" or f == "" for f in frames):',
        replacement='    if False and (len(frames) > 1 or any(f == "detector" or f == "" for f in frames)):',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c2_source_frame",
        negative_test="tests.test_wave3_campaigns.TestC2LvkKerrArea.test_c2_unconditional_detector_to_source_frame_guard",
        description="Allows mixed detector/source mass frames across LVK ringdown t0 sweeps",
    ),
    GuardMutant(
        mutant_id="c2_super_extremal_spin_disabled",
        rel_path="campaigns/c2_lvk_kerr_area.py",
        anchor="    if not math.isfinite(spin_chi) or abs(spin_chi) > 1.0:",
        replacement="    if False and (not math.isfinite(spin_chi) or abs(spin_chi) > 1.0):",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_c2_gate_and_posterior",
        negative_test="tests.test_wave3_campaigns.TestC2LvkKerrArea.test_kerr_area_spin_anti_monotonicity_and_schwarzschild_proxy_counterexample",
        description="Allows super-extremal |chi| > 1 black hole spin past Kerr bound",
    ),
    # --- guards/pple_receipt.py ---
    GuardMutant(
        mutant_id="pple_trust_tier_check_disabled",
        rel_path="guards/pple_receipt.py",
        anchor='    if receipt.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER:',
        replacement='    if False and receipt.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER:',
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_class_c_receipt",
        negative_test="tests.test_rsi_guard.TestPpleV1AndClassCReceipt.test_class_c_receipt_requires_immutable_trust_tier_and_zero_pii",
        description="Disables immutable Class-C trust_tier tag check on Wave 2 receipts",
    ),
    GuardMutant(
        mutant_id="pple_crc32_check_disabled",
        rel_path="guards/pple_receipt.py",
        anchor="    if expected_crc != actual_crc:",
        replacement="    if False and expected_crc != actual_crc:",
        positive_test="tests.test_guard_mutation.TestGuardMutationPositiveControls.test_pple_v1_valid_roundtrip",
        negative_test="tests.test_rsi_guard.TestPpleV1AndClassCReceipt.test_pple_v1_roundtrip_and_crc_tamper",
        description="Disables IEEE CRC32 integrity check on PPLE v1 engine.bin",
    ),
    GuardMutant(
        mutant_id="pple_chain_tip_check_disabled",
        rel_path="guards/pple_receipt.py",
        anchor="    if not errs and _tip != chain_acc:",
        replacement="    if False and not errs and _tip != chain_acc:",
        positive_test="tests.test_guard_mutation.TestGuardMutationPositiveControls.test_pple_v1_valid_roundtrip",
        negative_test="tests.test_rsi_guard.TestPpleV1AndClassCReceipt.test_pple_v1_chain_tip_forgery_and_empty_episodes_rejected",
        description="Disables header chain_tip SHA-256 verification on PPLE v1 engine.bin",
    ),
    GuardMutant(
        mutant_id="pple_first_unjustified_disabled",
        rel_path="guards/pple_receipt.py",
        anchor="    if not isinstance(fus, str) or fus.strip().lower() in _INVALID_FIRST_UNJUSTIFIED_VALUES:",
        replacement="    if False and (not isinstance(fus, str) or fus.strip().lower() in _INVALID_FIRST_UNJUSTIFIED_VALUES):",
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_class_c_receipt",
        negative_test="tests.test_epistemic_guards.TestBlindReviewAndReceiptFirewall.test_receipt_rejects_empty_first_unjustified_step_and_unverified_promotion",
        description="Disables non-empty first_unjustified_step enforcement on Class-C receipts",
    ),
    # --- guards/blind_review.py ---
    GuardMutant(
        mutant_id="blind_anti_collusion_disabled",
        rel_path="guards/blind_review.py",
        anchor="        elif claimant_id and rev_id == claimant_id:",
        replacement="        elif False and claimant_id and rev_id == claimant_id:",
        positive_test="tests.test_epistemic_guards.TestBlindReviewAndReceiptFirewall.test_non_null_claim_blocks_until_all_three_blind_audits_and_repro_pass",
        negative_test="tests.test_epistemic_guards.TestBlindReviewAndReceiptFirewall.test_anti_collusion_self_review_and_shared_reviewer_rejected",
        description="Disables anti-collusion reviewer_id == claimant_id rejection",
    ),
    GuardMutant(
        mutant_id="blind_reproducer_overlap_disabled",
        rel_path="guards/blind_review.py",
        anchor="        elif rep_id in reviewer_ids:",
        replacement="        elif False and rep_id in reviewer_ids:",
        positive_test="tests.test_epistemic_guards.TestBlindReviewAndReceiptFirewall.test_blind_review_packet_and_cli_roundtrip",
        negative_test="tests.test_epistemic_guards.TestBlindReviewAndReceiptFirewall.test_reproducer_overlap_and_nan_drift_rejected",
        description="Disables anti-collusion reproducer_id in reviewer_ids rejection",
    ),
    # --- guards/saturation.py ---
    GuardMutant(
        mutant_id="saturation_obstruction_halt_disabled",
        rel_path="guards/saturation.py",
        anchor="        and consecutive_same_obstruction >= max_consecutive_same_obstruction",
        replacement="        and False and consecutive_same_obstruction >= max_consecutive_same_obstruction",
        positive_test="tests.test_epistemic_guards.TestSaturationMonitors.test_wave2_information_plateau_halts_early",
        negative_test="tests.test_epistemic_guards.TestSaturationMonitors.test_wave2_repeated_irreducible_obstruction_halts",
        description="Disables repeated irreducible-obstruction early saturation stop",
    ),
    # --- guards/spec_amendment_critic.py ---
    GuardMutant(
        mutant_id="amend_proof_blind_leak_disabled",
        rel_path="guards/spec_amendment_critic.py",
        anchor="            if raw_key in FORBIDDEN_PROOF_LEAK_KEYS:",
        replacement="            if False and raw_key in FORBIDDEN_PROOF_LEAK_KEYS:",
        positive_test="tests.test_spec_amendment_critic.TestSpecAmendmentCritic.test_valid_neutral_amendment_accepted",
        negative_test="tests.test_spec_amendment_critic.TestSpecAmendmentCritic.test_proof_attempt_leak_rejected_fail_closed",
        description="Disables proof-blind leaked prover-transcript key firewall",
    ),
    GuardMutant(
        mutant_id="amend_anti_collusion_disabled",
        rel_path="guards/spec_amendment_critic.py",
        anchor="    elif proposer_id and critic_id == proposer_id:",
        replacement="    elif False and proposer_id and critic_id == proposer_id:",
        positive_test="tests.test_spec_amendment_critic.TestSpecAmendmentCritic.test_valid_neutral_amendment_accepted",
        negative_test="tests.test_spec_amendment_critic.TestSpecAmendmentCritic.test_anti_collusion_self_approval_rejected",
        description="Disables anti-collusion critic_id == proposer_id self-approval check",
    ),
    GuardMutant(
        mutant_id="amend_weakening_escalation_disabled",
        rel_path="guards/spec_amendment_critic.py",
        anchor='    is_weakening = change_class == "weakening" or weakens_flag is True',
        replacement="    is_weakening = False",
        positive_test="tests.test_spec_amendment_critic.TestSpecAmendmentCritic.test_valid_neutral_amendment_accepted",
        negative_test="tests.test_spec_amendment_critic.TestSpecAmendmentCritic.test_security_weakening_escalates_as_bug_candidate",
        description="Disables unconditional weakening rejection & bug_candidate escalation",
    ),
    GuardMutant(
        mutant_id="amend_trusted_approval_disabled",
        rel_path="guards/spec_amendment_critic.py",
        anchor="    elif touches_trusted:",
        replacement="    elif False and touches_trusted:",
        positive_test="tests.test_spec_amendment_critic.TestSpecAmendmentCritic.test_valid_trusted_assumption_amendment_with_distinct_principal_approval_accepted",
        negative_test="tests.test_spec_amendment_critic.TestSpecAmendmentCritic.test_trusted_assumption_change_requires_distinct_principal_approval",
        description="Disables principal approval gate on trusted-assumption amendments",
    ),
    # --- campaigns/fleet_arbiter.py & campaigns/nightly_orchestrator.py ---
    GuardMutant(
        mutant_id="tri_ultra_total_reserve_floor_disabled",
        rel_path="campaigns/fleet_arbiter.py",
        anchor="    if proj_total_treasury < TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:",
        replacement="    if False and proj_total_treasury < TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:",
        positive_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_valid_tri_ultra_allocation_g4_q411_and_http503_failover",
        negative_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_combined_5500_cu_reserve_floor_enforced",
        description="Disables combined 5,500.0 CU Tri-Ultra 3-pool reserve floor check",
    ),
    GuardMutant(
        mutant_id="tri_ultra_per_slot_reserve_floor_disabled",
        rel_path="campaigns/fleet_arbiter.py",
        anchor="        if st.balance_cu - est_cu < st.reserve_floor_cu:",
        replacement="        if False and st.balance_cu - est_cu < st.reserve_floor_cu:",
        positive_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_valid_tri_ultra_allocation_g4_q411_and_http503_failover",
        negative_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_per_slot_reserve_floor_enforced_even_when_total_above_5500",
        description="Disables per-slot CU reserve floor (U1 >= 3500, U2/U3 >= 1000)",
    ),
    GuardMutant(
        mutant_id="tri_ultra_fifo_burst_without_4500_disabled",
        rel_path="campaigns/fleet_arbiter.py",
        anchor="    fifo_harvest_active = any(s.balance_cu > FIFO_HARVEST_SLOT_THRESHOLD_CU for s in auth_slots)",
        replacement="    fifo_harvest_active = True",
        positive_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_valid_tri_ultra_allocation_g4_q411_and_http503_failover",
        negative_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_sustainable_165_cap_blocks_220_fifo_burst_when_no_slot_above_4500",
        description="Unlocks 220 CU/day 90-day-FIFO harvest burst even when no slot exceeds 4,500 CU",
    ),
    GuardMutant(
        mutant_id="tri_ultra_pt_protopia_fair_share_starvation_disabled",
        rel_path="campaigns/fleet_arbiter.py",
        anchor="    if proj_tenant_day > my_guarantee and fleet_headroom_after_run < required_sibling_holdback:",
        replacement="    if False and proj_tenant_day > my_guarantee and fleet_headroom_after_run < required_sibling_holdback:",
        positive_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_valid_tri_ultra_allocation_g4_q411_and_http503_failover",
        negative_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_pt_protopia_50cu_fair_share_reservation_prevents_starvation",
        description="Disables Port Townsend Protopia 50 CU/day guaranteed fair-share anti-starvation guard",
    ),
    GuardMutant(
        mutant_id="tri_ultra_pt_protopia_sibling_stop_disabled",
        rel_path="campaigns/fleet_arbiter.py",
        anchor="    if owner is None or owner != caller_tenant:",
        replacement="    if False and (owner is None or owner != caller_tenant):",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_own_session_may_be_stopped",
        negative_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_mutual_sibling_session_protection_blocks_stopping_pt_protopia",
        description="Allows cross-fleet termination of protected Port Townsend Protopia or sibling sessions",
    ),
    GuardMutant(
        mutant_id="tri_ultra_fp64_g4_leak_disabled",
        rel_path="campaigns/fleet_arbiter.py",
        anchor="    if requires_fp64 and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:",
        replacement="    if False and requires_fp64 and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:",
        positive_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_valid_tri_ultra_allocation_g4_q411_and_http503_failover",
        negative_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_fp64_rejects_g4_blackwell_while_allowing_a100_h100",
        description="Allows G4 96GB Blackwell (1:64 FP64) to execute FP64-mandated campaigns",
    ),
    GuardMutant(
        mutant_id="local_gpu_desk_presence_preempt_disabled",
        rel_path="campaigns/fleet_arbiter.py",
        anchor='    if presence == "PRESENT" and not explicit_foreground_override:',
        replacement='    if False and presence == "PRESENT" and not explicit_foreground_override:',
        positive_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_native_extreme_dual_host_lease_away_and_pt_cooperative_yield",
        negative_test="tests.test_tri_ultra_and_arbiter.TestTriUltraFleetArbiter.test_desk_presence_present_and_foreign_vram_preempt_immediately",
        description="Disables immediate DeskPresence==PRESENT preemption on local Native Extreme RTX 5090 lease",
    ),
    GuardMutant(
        mutant_id="nightly_unarmed_autonomous_rsi_disabled",
        rel_path="campaigns/nightly_orchestrator.py",
        anchor="    if not arm.armed_by_human:",
        replacement="    if False and not arm.armed_by_human:",
        positive_test="tests.test_tri_ultra_and_arbiter.TestNightlyOrchestrator.test_armed_bounded_6_track_night_shift_plan_succeeds",
        negative_test="tests.test_tri_ultra_and_arbiter.TestNightlyOrchestrator.test_unarmed_default_fails_closed_and_llm_fanout_capped",
        description="Allows unattended night-shift synthesis without explicit human arming",
    ),
    GuardMutant(
        mutant_id="sidecar_desk_presence_failopen_disabled",
        rel_path="campaigns/overnight_sidecar.py",
        anchor="    if paused:",
        replacement="    if False and paused:",
        positive_test="tests.test_overnight_sidecar.TestOvernightSidecar.test_sleep_mode_away_and_within_window_passes",
        negative_test="tests.test_overnight_sidecar.TestOvernightSidecar.test_unreachable_or_present_desk_fails_closed",
        description="Allows overnight sidecar to treat paused DeskPresence as AWAY",
    ),
    GuardMutant(
        mutant_id="sidecar_bedside_sleep_mode_override_disabled",
        rel_path="campaigns/overnight_sidecar.py",
        anchor="    elif sleep_mode:",
        replacement="    elif False and sleep_mode:",
        positive_test="tests.test_overnight_sidecar.TestOvernightSidecar.test_unreachable_or_present_desk_fails_closed",
        negative_test="tests.test_overnight_sidecar.TestOvernightSidecar.test_phone_sleep_mode_and_bedside_wireless_dock_qualification",
        description="Disables phone sleep_mode override of bedside wireless-docked present_at_desk state",
    ),
    GuardMutant(
        mutant_id="sidecar_thermal_ceiling_disabled",
        rel_path="campaigns/overnight_sidecar.py",
        anchor="    if gpu.available and gpu.temp_c >= MAX_SAFE_GPU_TEMP_C:",
        replacement="    if False and gpu.available and gpu.temp_c >= MAX_SAFE_GPU_TEMP_C:",
        positive_test="tests.test_overnight_sidecar.TestOvernightSidecar.test_sleep_mode_away_and_within_window_passes",
        negative_test="tests.test_overnight_sidecar.TestOvernightSidecar.test_gpu_thermal_ceiling_and_foreign_vram_preempt",
        description="Disables local RTX 5090 thermal ceiling preemption in overnight sidecar",
    ),
    GuardMutant(
        mutant_id="sidecar_worktree_confinement_disabled",
        rel_path="campaigns/overnight_sidecar.py",
        anchor='    if "/../" in norm_posix or norm_posix.startswith("../") or norm_posix.endswith("/..") or norm_posix == "..":',
        replacement='    if False and ("/../" in norm_posix or norm_posix.startswith("../") or norm_posix.endswith("/..") or norm_posix == ".."):',
        positive_test="tests.test_overnight_sidecar.TestOvernightSidecar.test_sleep_mode_away_and_within_window_passes",
        negative_test="tests.test_overnight_sidecar.TestOvernightSidecar.test_worktree_confinement_blocks_traversal_and_live_checkouts",
        description="Disables .. path-traversal confinement on isolated overnight worktree root",
    ),
    GuardMutant(
        mutant_id="sidecar_execute_unarmed_disabled",
        rel_path="campaigns/overnight_sidecar.py",
        anchor="    if not armed_by_human or not execute_requested:",
        replacement="    if False and (not armed_by_human or not execute_requested):",
        positive_test="tests.test_overnight_execution.TestOvernightSidecarExecute.test_execute_bounded_night_shift_runs_episodes_records_ledger_and_honors_present",
        negative_test="tests.test_overnight_execution.TestOvernightSidecarExecute.test_execute_refuses_fail_closed_when_unarmed",
        description="Disables explicit human arming fail-closed refusal for overnight sidecar --execute mode",
    ),
    GuardMutant(
        mutant_id="cegis_crypto_ct_branch_guard_disabled",
        rel_path="campaigns/rtx5090_cegis_crypto.py",
        anchor="        if op in BRANCH_OPCODES:",
        replacement="        if False and op in BRANCH_OPCODES:",
        positive_test="tests.test_overnight_execution.TestCegisCryptoSuperopt.test_cegis_crypto_all_3_primitives_and_3_isas_verified",
        negative_test="tests.test_overnight_execution.TestCegisCryptoSuperopt.test_cegis_crypto_mutant_suite_kills_all_mutants_including_branch_leak",
        description="Disables constant-time secret-dependent branch detection in CEGIS crypto verifier",
    ),
    GuardMutant(
        mutant_id="lyapunov_swingup_lsb_tamper_guard_disabled",
        rel_path="campaigns/lyapunov_swingup_discovery.py",
        anchor='    if not (neg["bias_1lsb_minus_leaf_rejected"] or neg["bias_1lsb_plus_leaf_rejected"]):',
        replacement='    if False and not (neg["bias_1lsb_minus_leaf_rejected"] or neg["bias_1lsb_plus_leaf_rejected"]):',
        positive_test="tests.test_overnight_execution.TestNonLocalLyapunovDiscovery.test_acrobot_aff4_and_global_energy_replay_passes",
        negative_test="tests.test_overnight_execution.TestNonLocalLyapunovDiscovery.test_lyapunov_weakened_margin_1lsb_bypass_fails_closed",
        description="Disables 1-LSB bias tamper rejection check in frontier Lyapunov verifier",
    ),
    # --- campaigns/tri_ultra_swarm_runner.py ---
    GuardMutant(
        mutant_id="swarm_fp64_g4_ban_disabled",
        rel_path="campaigns/tri_ultra_swarm_runner.py",
        anchor='        if job.requires_fp64 and spec.is_accelerator and sk not in FP64_ALLOWED_GPU_SKUS:\n            violations.append(f"fp64_sku_forbidden:{job.job_id}:{sk}")',
        replacement='        if False and job.requires_fp64 and spec.is_accelerator and sk not in FP64_ALLOWED_GPU_SKUS:\n            violations.append(f"fp64_sku_forbidden:{job.job_id}:{sk}")',
        positive_test="tests.test_tri_ultra_swarm_runner.TestTriUltraSwarmRunner.test_default_3pool_plan_valid_and_harvests_u1",
        negative_test="tests.test_tri_ultra_swarm_runner.TestTriUltraSwarmRunner.test_fp64_on_g4_or_l4_rejected_fail_closed",
        description="Disables strict FP64 GPU SKU ban on non-FP64 accelerators (G4/L4/T4/TPU) in 3-pool swarm runner",
    ),
    # --- control/clf_cbf_crown_nd.py ---
    GuardMutant(
        mutant_id="swarm_shard_completeness_gap_check_disabled",
        rel_path="control/clf_cbf_crown_nd.py",
        anchor='    if seen_indices != expected_indices or len(shards) != expected_n:\n        errors.append(\n            f"shard_completeness_gap:expected={sorted(expected_indices)},got={sorted(seen_indices)}"\n        )\n        return {"ok": False, "errors": errors, "total_leaves": 0}',
        replacement='    if False and (seen_indices != expected_indices or len(shards) != expected_n):\n        errors.append(\n            f"shard_completeness_gap:expected={sorted(expected_indices)},got={sorted(seen_indices)}"\n        )\n        return {"ok": False, "errors": errors, "total_leaves": 0}',
        positive_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_plaquette8d_and_quadrotor12d_end_to_end_pass",
        negative_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_missing_bab_shard_gap_rejected_fail_closed",
        description="Disables multi-GPU BaB root-shard index completeness check in CLF-CBF verifier",
    ),
    GuardMutant(
        mutant_id="clfcbf_barrier_safety_separation_disabled",
        rel_path="control/clf_cbf_crown_nd.py",
        anchor="    if h_upper > -spec.eta_cbf_q20:\n        return False, h_upper",
        replacement="    if False and h_upper > -spec.eta_cbf_q20:\n        return False, h_upper",
        positive_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_unsafe_barrier_separation_valid_box_passes",
        negative_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_unsafe_barrier_separation_breach_rejected",
        description="Disables unsafe-set barrier separation check (h_psi <= -eta_cbf on U) in CLF-CBF verifier",
    ),
    GuardMutant(
        mutant_id="clfcbf_1lsb_cbf_tamper_guard_disabled",
        rel_path="control/clf_cbf_crown_nd.py",
        anchor="    all_ok = (\n        ctrl_1lsb_rejected\n        and cbf_1lsb_rejected\n        and passive_u0_rejected\n        and unsafe_breach_rejected\n    )",
        replacement="    all_ok = (\n        ctrl_1lsb_rejected\n        and True\n        and passive_u0_rejected\n        and unsafe_breach_rejected\n    )",
        positive_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_plaquette8d_and_quadrotor12d_end_to_end_pass",
        negative_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_weakened_cbf_margin_1lsb_bypass_fails_closed",
        description="Disables 1-LSB CBF bias tamper rejection check in CLF-CBF negative control auditor",
    ),
    GuardMutant(
        mutant_id="clfcbf_hidden_leaf_overlap_ignored",
        rel_path="control/clf_cbf_crown_nd.py",
        anchor="    if overlap is not None:",
        replacement="    if False and overlap is not None:",
        positive_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_plaquette8d_and_quadrotor12d_end_to_end_pass",
        negative_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_duplicated_leaf_cannot_hide_a_gap",
        description="Lets a duplicated leaf make up for the volume of a missing one in the CLF-CBF shard merge",
    ),
    GuardMutant(
        mutant_id="clfcbf_machine_code_parity_ignored",
        rel_path="control/clf_cbf_crown_nd.py",
        anchor="    parity_ok = all(count == len(vectors) for count in matches.values())",
        replacement="    parity_ok = True",
        positive_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_plaquette8d_and_quadrotor12d_end_to_end_pass",
        negative_test="tests.test_clf_cbf_crown_nd.TestClfCbfCrownND.test_machine_code_that_computes_something_else_is_not_ok",
        description="Reports machine code as ok although it computes something else than the controller",
    ),
    # --- wave2/sbi_flow_boed_18d.py ---
    GuardMutant(
        mutant_id="sbi18d_ood_misspecification_gate_disabled",
        rel_path="wave2/sbi_flow_boed_18d.py",
        anchor='            if (\n                float(ood.get("ood_exact_ll_rejection_rate", -1.0)) < OOD_MIN_EXACT_LL_REJECTION\n                or float(ood.get("id_false_rejection_rate", 9.0)) > ID_MAX_FALSE_REJECTION\n            ):\n                errs.append(f"{ename}:ood_misspecification_gate_failed")',
        replacement='            if False and (\n                float(ood.get("ood_exact_ll_rejection_rate", -1.0)) < OOD_MIN_EXACT_LL_REJECTION\n                or float(ood.get("id_false_rejection_rate", 9.0)) > ID_MAX_FALSE_REJECTION\n            ):\n                errs.append(f"{ename}:ood_misspecification_gate_failed")',
        positive_test="tests.test_sbi_flow_boed_18d.TestSbiFlowBoed18D.test_smoke_18d_calibration_fp64_and_oed_lock_pass",
        negative_test="tests.test_sbi_flow_boed_18d.TestSbiFlowBoed18D.test_overconfident_ood_misspecification_rejected",
        description="Disables exact-LL OOD misspecification rejection firewall in 18D Neural SBI validator",
    ),
    GuardMutant(
        mutant_id="sbi18d_class_c_quarantine_guard_disabled",
        rel_path="wave2/sbi_flow_boed_18d.py",
        anchor='    if report.get("epistemic_class") != EPISTEMIC_CLASS_C_QUARANTINED:\n        errs.append(\n            f"class_c_quarantine_violation:epistemic_class={report.get(\'epistemic_class\')!r}"\n        )',
        replacement='    if False and report.get("epistemic_class") != EPISTEMIC_CLASS_C_QUARANTINED:\n        errs.append(\n            f"class_c_quarantine_violation:epistemic_class={report.get(\'epistemic_class\')!r}"\n        )',
        positive_test="tests.test_sbi_flow_boed_18d.TestSbiFlowBoed18D.test_smoke_18d_calibration_fp64_and_oed_lock_pass",
        negative_test="tests.test_sbi_flow_boed_18d.TestSbiFlowBoed18D.test_class_c_mislabeling_as_class_a_rejected",
        description="Disables Class-C epistemic quarantine enforcement in 18D Neural SBI validator",
    ),
    # --- forge/prover_swarm.py ---
    GuardMutant(
        mutant_id="prover_swarm_prefix_smuggle_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if prefix.strip():\n        raise StatementPinViolationError(",
        replacement="    if False and prefix.strip():\n        raise StatementPinViolationError(",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_statement_pin_accepts_valid_proof_body_change",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_statement_pin_rejects_prefix_variable_def_and_trailing_shadow_smuggling",
        description="Disables zero-prefix smuggling check blocking `variable (h : False)` / `def` / `instance` before pinned theorem header",
    ),
    GuardMutant(
        mutant_id="prover_swarm_print_axioms_strict_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if total_hits != 1:\n        return False, [], f\"print_axioms_strict_mismatch:zero_hits={zero_hits},list_hits={len(list_hits)}\"",
        replacement="    if False and total_hits != 1:\n        return False, [], f\"print_axioms_strict_mismatch:zero_hits={zero_hits},list_hits={len(list_hits)}\"",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_strict_print_axioms_parser_accepts_single_anchored_output",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_strict_print_axioms_parser_blocks_trace_spoofing_and_missing_output",
        description="Disables strict single-line `#print axioms` count guard allowing trace spoofing or missing output to fail open",
    ),
    GuardMutant(
        mutant_id="prover_swarm_statement_pin_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if candidate_sha != target.statement_sha256:\n        raise StatementPinViolationError(",
        replacement="    if False and candidate_sha != target.statement_sha256:\n        raise StatementPinViolationError(",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_statement_pin_accepts_valid_proof_body_change",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_statement_pin_rejects_weakened_conclusion_or_hypothesis",
        description="Disables SHA-256 pinned theorem statement integrity check in Forge Prover Swarm",
    ),
    GuardMutant(
        mutant_id="prover_swarm_forbidden_tactics_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if forbidden_hits:\n        raise ForbiddenTacticError(",
        replacement="    if False and forbidden_hits:\n        raise ForbiddenTacticError(",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_forbidden_tactics_allows_clean_proof",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_forbidden_tactics_rejects_all_banned_escapes",
        description="Disables forbidden tactics/commands (sorry/admit/axiom/native_decide/prelude/unsafe) gate in Forge Prover Swarm",
    ),
    GuardMutant(
        mutant_id="prover_swarm_slean_only_promotion_firewall_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if not (stock_checked and stock_verified and stock_rc == 0):\n        raise PromotionFirewallError(",
        replacement="    if False and not (stock_checked and stock_verified and stock_rc == 0):\n        raise PromotionFirewallError(",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_promotion_firewall_accepts_stock_verified_verdict",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_promotion_firewall_rejects_slean_only_promotion",
        description="Disables stock Lean v4.37.0 promotion firewall allowing unverified slean-only passes",
    ),
    # --- campaigns/pqc_superopt_swarm.py ---
    GuardMutant(
        mutant_id="pqc_ct_branch_guard_disabled",
        rel_path="campaigns/pqc_superopt_swarm.py",
        anchor="        if op in BRANCH_OPCODES:\n            branch_count += 1",
        replacement="        if False and op in BRANCH_OPCODES:\n            branch_count += 1",
        positive_test="tests.test_pqc_superopt_swarm.TestPqcSuperoptSwarm.test_ct_static_taint_guard_positive_all_21_kernels",
        negative_test="tests.test_pqc_superopt_swarm.TestPqcSuperoptSwarm.test_ct_static_taint_guard_rejects_branches_mem_div_secret_shift_and_callee_clobber",
        description="Disables constant-time branch opcode detection in verify_pqc_constant_time",
    ),
    GuardMutant(
        mutant_id="pqc_mlkem_mont_congruence_disabled",
        rel_path="campaigns/pqc_superopt_swarm.py",
        anchor="        if (r_s * 65536 - a_s) % MLKEM_Q != 0:",
        replacement="        if False and (r_s * 65536 - a_s) % MLKEM_Q != 0:",
        positive_test="tests.test_pqc_superopt_swarm.TestPqcSuperoptSwarm.test_mlkem_montgomery_fips203_vectors_and_congruence",
        negative_test="tests.test_pqc_superopt_swarm.TestPqcSuperoptSwarm.test_mlkem_montgomery_guard_rejects_wrong_qinv_3328",
        description="Disables FIPS 203 Montgomery modular congruence check (r*2^16 == a mod 3329)",
    ),
    GuardMutant(
        mutant_id="pqc_x25519_fold_congruence_disabled",
        rel_path="campaigns/pqc_superopt_swarm.py",
        anchor="        if v_out >= X25519_PRIME or (v_out % X25519_PRIME) != (v_in % X25519_PRIME):",
        replacement="        if False and (v_out >= X25519_PRIME or (v_out % X25519_PRIME) != (v_in % X25519_PRIME)):",
        positive_test="tests.test_pqc_superopt_swarm.TestPqcSuperoptSwarm.test_x25519_carry_fold_25519_boundaries_and_canonical",
        negative_test="tests.test_pqc_superopt_swarm.TestPqcSuperoptSwarm.test_x25519_fold_guard_rejects_wrong_fold_const_17",
        description="Disables RFC 7748 F_{2^255-19} canonical bound & field congruence check",
    ),
    GuardMutant(
        mutant_id="pqc_aarch64_imm12_encoding_disabled",
        rel_path="campaigns/pqc_superopt_swarm.py",
        anchor='                if not encodable:\n                    violations.append(f"aarch64_addsub_imm12_oob:{pc}:{op}:{imm}")',
        replacement='                if False and not encodable:\n                    violations.append(f"aarch64_addsub_imm12_oob:{pc}:{op}:{imm}")',
        positive_test="tests.test_pqc_superopt_swarm.TestPqcSuperoptSwarm.test_ct_static_taint_guard_positive_all_21_kernels",
        negative_test="tests.test_pqc_superopt_swarm.TestPqcSuperoptSwarm.test_aarch64_immediate_encoding_and_negative_reg_rejected",
        description="Disables ARMv8-A 12-bit shifted immediate legality check in verify_pqc_constant_time",
    ),
    # --- campaigns/metal_smt_silicon_fuzz.py ---
    GuardMutant(
        mutant_id="metal_fuzz_gcp_config_allowlist_disabled",
        rel_path="campaigns/metal_smt_silicon_fuzz.py",
        anchor="    if not cfg or cfg in FORBIDDEN_GCP_CONFIGS or cfg not in ALLOWED_GCP_CONFIGS:",
        replacement="    if False and (not cfg or cfg in FORBIDDEN_GCP_CONFIGS or cfg not in ALLOWED_GCP_CONFIGS):",
        positive_test="tests.test_metal_smt_silicon_fuzz.TestMetalSmtSiliconFuzzGuards.test_gcp_credit_and_spot_guard_accepts_valid_u3_spot",
        negative_test="tests.test_metal_smt_silicon_fuzz.TestMetalSmtSiliconFuzzGuards.test_gcp_credit_and_spot_guard_blocks_default_and_non_allowlisted",
        description="Disables GCP U3 config allowlist and default/primary block in assert_gcp_credit_and_spot_guard",
    ),
    GuardMutant(
        mutant_id="metal_fuzz_soundness_disagreement_check_disabled",
        rel_path="campaigns/metal_smt_silicon_fuzz.py",
        anchor="    if disagreements != 0:",
        replacement="    if False and disagreements != 0:",
        positive_test="tests.test_metal_smt_silicon_fuzz.TestMetalSmtSiliconFuzzGuards.test_zero_soundness_disagreements_passes_clean_receipt",
        negative_test="tests.test_metal_smt_silicon_fuzz.TestMetalSmtSiliconFuzzGuards.test_zero_soundness_disagreements_fails_closed_on_disagreement_or_lrat_gap",
        description="Disables zero soundness-disagreement fail-closed check in assert_zero_soundness_disagreements",
    ),
    GuardMutant(
        mutant_id="metal_fuzz_rtl_mutation_floor_disabled",
        rel_path="campaigns/metal_smt_silicon_fuzz.py",
        anchor="    if kill_rate < min_kill_rate:",
        replacement="    if False and kill_rate < min_kill_rate:",
        positive_test="tests.test_metal_smt_silicon_fuzz.TestMetalSmtSiliconFuzzGuards.test_rtl_mutation_floor_passes_honest_receipt",
        negative_test="tests.test_metal_smt_silicon_fuzz.TestMetalSmtSiliconFuzzGuards.test_rtl_mutation_floor_fails_closed_on_bypassed_tb_build_errors_or_low_kill_rate",
        description="Disables minimum RTL kill-rate floor check in assert_rtl_mutation_floor",
    ),
    GuardMutant(
        mutant_id="occam_ast_vocab_size_none_guard_disabled",
        rel_path="wave2/occam.py",
        anchor="        if vocab_size is None:",
        replacement="        if False and vocab_size is None:",
        positive_test="tests.test_occam_kraft_mdl.TestOccamKraftMDL.test_prefix_free_ast_enumeration_kraft_sum_le_one",
        negative_test="tests.test_occam_kraft_mdl.TestOccamKraftMDL.test_prefix_free_ast_rejects_missing_or_invalid_vocab_size",
        description="Disables explicit fixed vocab_size requirement in prefix_free_bdag_code_bits",
    ),
    GuardMutant(
        mutant_id="occam_savi_bic_k_gt_zero_guard_disabled",
        rel_path="wave2/occam.py",
        anchor="    savi_evalue_eligible = grammar_kraft_valid and (k == 0 or log_z is not None)",
        replacement="    savi_evalue_eligible = grammar_kraft_valid",
        positive_test="tests.test_occam_kraft_mdl.TestOccamKraftMDL.test_compute_clean_room_mdl_fixed_hypothesis_and_bayesian_logz_savi_eligible",
        negative_test="tests.test_occam_kraft_mdl.TestOccamKraftMDL.test_compute_clean_room_mdl_quarantines_bic_k_gt_zero_and_unverified_bits",
        description="Allows asymptotic k > 0 BIC scores without Bayesian log_z to claim SAVI e-value eligibility",
    ),
    GuardMutant(
        mutant_id="occam_legacy_depth_require_kraft_guard_disabled",
        rel_path="wave2/occam.py",
        anchor=(
            '        if require_kraft_valid:\n'
            '            raise ValueError(\n'
            '                "Non-Kraft operator_grammar_depth fallback rejected under require_kraft_valid=True; "'
        ),
        replacement=(
            '        if False and require_kraft_valid:\n'
            '            raise ValueError(\n'
            '                "Non-Kraft operator_grammar_depth fallback rejected under require_kraft_valid=True; "'
        ),
        positive_test="tests.test_occam_kraft_mdl.TestOccamKraftMDL.test_compute_clean_room_mdl_fixed_hypothesis_and_bayesian_logz_savi_eligible",
        negative_test="tests.test_occam_kraft_mdl.TestOccamKraftMDL.test_compute_clean_room_mdl_legacy_fallback_and_input_validation",
        description="Disables fail-closed rejection of non-Kraft legacy operator_grammar_depth fallback under require_kraft_valid=True",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_eq9_kraft_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if not eq9_valid or eq9_kraft > 1.0 + 1e-9:\n        raise ValueError(f"eq9_kraft_violation: kraft_sum={eq9_kraft}")',
        replacement='    if False and (not eq9_valid or eq9_kraft > 1.0 + 1e-9):\n        raise ValueError(f"eq9_kraft_violation: kraft_sum={eq9_kraft}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables Eq. (9) ELBO Kraft <= 1 supermartingale gate in MDL-596 live canary mirror",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_eq9_nondegenerate_step_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if eq9_max_e1 <= 1.0:\n        raise ValueError(f"eq9_degenerate_constant_or_decaying_step: max_step_e1={eq9_max_e1}")',
        replacement='    if False and eq9_max_e1 <= 1.0:\n        raise ValueError(f"eq9_degenerate_constant_or_decaying_step: max_step_e1={eq9_max_e1}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables non-degenerate max_step_e1 > 1.0 check on Eq. (9) ELBO canary",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_eq9_supermartingale_e1_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if eq9_e1 > 1.0 + 1e-9:\n        raise ValueError(f"eq9_supermartingale_violation: E[E_1]={eq9_e1}")',
        replacement='    if False and eq9_e1 > 1.0 + 1e-9:\n        raise ValueError(f"eq9_supermartingale_violation: E[E_1]={eq9_e1}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables E[E_1] <= 1 supermartingale check on Eq. (9) ELBO canary",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_eq9_ville_fpr_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if eq9_fpr > ALPHA_VILLE + 0.005:\n        raise ValueError(f"eq9_ville_fpr_breach: fpr={eq9_fpr}")',
        replacement='    if False and eq9_fpr > ALPHA_VILLE + 0.005:\n        raise ValueError(f"eq9_ville_fpr_breach: fpr={eq9_fpr}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables Ville FPR <= 0.055 check on Eq. (9) ELBO canary",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_bayes_ville_fpr_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if bayes_fpr > ALPHA_VILLE + 0.005:\n        raise ValueError(f"bayes_ville_fpr_breach: fpr={bayes_fpr}")',
        replacement='    if False and bayes_fpr > ALPHA_VILLE + 0.005:\n        raise ValueError(f"bayes_ville_fpr_breach: fpr={bayes_fpr}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables Ville FPR <= 0.055 check on Bayes martingale baseline",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_eq10_blowup_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if eq10_valid or eq10_kraft <= 1.30:\n        raise ValueError(f"eq10_counterexample_not_caught: kraft_sum={eq10_kraft}")',
        replacement='    if False and (eq10_valid or eq10_kraft <= 1.30):\n        raise ValueError(f"eq10_counterexample_not_caught: kraft_sum={eq10_kraft}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables fail-closed check requiring the planted Eq. (10) Fin 2 counterexample to breach Kraft > 1",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_eq10_ville_blowup_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if eq10_fpr < 0.95:\n        raise ValueError(f"eq10_blowup_not_detected: fpr={eq10_fpr}")',
        replacement='    if False and eq10_fpr < 0.95:\n        raise ValueError(f"eq10_blowup_not_detected: fpr={eq10_fpr}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables fail-closed check requiring the planted Eq. (10) counterexample to trigger >= 95% Ville FPR",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_lpsi_separation_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if raw_valid or raw_sum <= 1.0:\n        raise ValueError(f"unheadered_codebook_kraft_not_violated: sum={raw_sum}")',
        replacement='    if False and (raw_valid or raw_sum <= 1.0):\n        raise ValueError(f"unheadered_codebook_kraft_not_violated: sum={raw_sum}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables fail-closed check verifying unheadered empirical codebook violates Kraft > 1",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_lpsi_fixed_slice_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if not slice_valid or slice_sum > 1.0 + 1e-9:\n        raise ValueError(f"fixed_mn_slice_kraft_failed: sum={slice_sum}")',
        replacement='    if False and (not slice_valid or slice_sum > 1.0 + 1e-9):\n        raise ValueError(f"fixed_mn_slice_kraft_failed: sum={slice_sum}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables fail-closed check verifying fixed-(M,N) type-class slice header satisfies Kraft <= 1",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_lpsi_headered_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if not lpsi_valid or lpsi_sum > 1.0 + 1e-9:\n        raise ValueError(f"lpsi_codebook_kraft_failed: sum={lpsi_sum}")',
        replacement='    if False and (not lpsi_valid or lpsi_sum > 1.0 + 1e-9):\n        raise ValueError(f"lpsi_codebook_kraft_failed: sum={lpsi_sum}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables fail-closed check verifying self-delimiting L^Psi header satisfies Kraft <= 1",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_occam_controls_gate_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if not all_passed:\n        raise ValueError(f"occam_fail_closed_controls_failed: {ctrl_rep.get(\'controls\')}")',
        replacement='    if False and not all_passed:\n        raise ValueError(f"occam_fail_closed_controls_failed: {ctrl_rep.get(\'controls\')}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables fail-closed check verifying all 5 wave2/occam.py Kraft & SAVI BIC quarantine controls pass",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_origin_allowlist_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if not allow_custom_origin and host != ALLOWED_LIVE_HOST:\n        raise ValueError(',
        replacement='    if False and not allow_custom_origin and host != ALLOWED_LIVE_HOST:\n        raise ValueError(',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_origin_validation_accepts_trusted_host",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_origin_validation_blocks_exfiltration_hosts_and_schemes",
        description="Disables HTTPS allowlist host check guarding 1Password Bearer tokens in live canary publisher",
    ),
    GuardMutant(
        mutant_id="mdl596_canary_finite_float_nan_guard_disabled",
        rel_path="campaigns/mdl596_kraft_canary.py",
        anchor='    if not math.isfinite(out):\n        raise ValueError(f"non_finite_field:{field}={val!r}")',
        replacement='    if False and not math.isfinite(out):\n        raise ValueError(f"non_finite_field:{field}={val!r}")',
        positive_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_full_canary_suite_passes_and_kills_all_three_mutants",
        negative_test="tests.test_mdl596_kraft_canary.TestMdl596KraftCanary.test_fail_closed_gates_reject_weakened_and_nan_reports",
        description="Disables math.isfinite guard that prevents NaN/inf fail-open bypasses across all MDL-596 canary gates",
    ),
    # --- guards/model_policy.py ---
    GuardMutant(
        mutant_id="model_flash_ban_disabled",
        rel_path="guards/model_policy.py",
        anchor="    if _FLASH_BAN_RE.search(norm):",
        replacement="    if False and _FLASH_BAN_RE.search(norm):",
        positive_test="tests.test_model_policy.TestModelPolicy.test_neon_models_allowed_across_standard_and_corpus_scopes",
        negative_test="tests.test_model_policy.TestModelPolicy.test_flash_models_hard_banned_everywhere",
        description="Disables unconditional Flash / Flash-Lite hard-ban in guards/model_policy.py",
    ),
    GuardMutant(
        mutant_id="model_argon_ban_disabled",
        rel_path="guards/model_policy.py",
        anchor="    if _ARGON_BAN_RE.search(norm):",
        replacement="    if False and _ARGON_BAN_RE.search(norm):",
        positive_test="tests.test_model_policy.TestModelPolicy.test_neon_models_allowed_across_standard_and_corpus_scopes",
        negative_test="tests.test_model_policy.TestModelPolicy.test_argon_models_hard_banned_everywhere",
        description="Disables unconditional Argon hard-ban in guards/model_policy.py",
    ),
    GuardMutant(
        mutant_id="model_sub_neon_ban_disabled",
        rel_path="guards/model_policy.py",
        anchor="    if _SUB_NEON_GENERAL_RE.search(norm) or (\n        not legacy_offline_fixture_only and _OPEN_WEIGHTS_SUB_NEON_RE.search(norm)\n    ):",
        replacement="    if False and (_SUB_NEON_GENERAL_RE.search(norm) or (\n        not legacy_offline_fixture_only and _OPEN_WEIGHTS_SUB_NEON_RE.search(norm)\n    )):",
        positive_test="tests.test_model_policy.TestModelPolicy.test_neon_models_allowed_across_standard_and_corpus_scopes",
        negative_test="tests.test_model_policy.TestModelPolicy.test_sub_neon_and_open_weights_models_hard_banned",
        description="Disables sub-Neon Hydrogen and 7B open-weights prover hard-ban in guards/model_policy.py",
    ),
    GuardMutant(
        mutant_id="model_carbon_non_research_scope_disabled",
        rel_path="guards/model_policy.py",
        anchor='        if run_scope != "research":',
        replacement='        if False and run_scope != "research":',
        positive_test="tests.test_model_policy.TestModelPolicy.test_carbon_allowed_strictly_in_research_scope",
        negative_test="tests.test_model_policy.TestModelPolicy.test_carbon_rejected_in_standard_and_corpus_swarm_scopes",
        description="Disables research-only scope confinement for Gemini Carbon in guards/model_policy.py",
    ),
    GuardMutant(
        mutant_id="model_helium_standard_scope_disabled",
        rel_path="guards/model_policy.py",
        anchor='        if run_scope != "corpus_module_swarm":',
        replacement='        if False and run_scope != "corpus_module_swarm":',
        positive_test="tests.test_model_policy.TestModelPolicy.test_helium_allowed_strictly_for_large_corpus_module_swarm",
        negative_test="tests.test_model_policy.TestModelPolicy.test_helium_rejected_in_standard_scope_or_below_min_modules",
        description="Disables corpus_module_swarm scope restriction for Gemini Helium in guards/model_policy.py",
    ),
    GuardMutant(
        mutant_id="model_helium_min_modules_disabled",
        rel_path="guards/model_policy.py",
        anchor="        if target_module_count < MIN_CORPUS_SWARM_MODULES:",
        replacement="        if False and target_module_count < MIN_CORPUS_SWARM_MODULES:",
        positive_test="tests.test_model_policy.TestModelPolicy.test_helium_allowed_strictly_for_large_corpus_module_swarm",
        negative_test="tests.test_model_policy.TestModelPolicy.test_helium_rejected_in_standard_scope_or_below_min_modules",
        description="Disables target_module_count >= 50 gate for Gemini Helium corpus-swarm exception",
    ),
    # --- forge/sim_ledger.py ---
    GuardMutant(
        mutant_id="sim_heldout_leak_disabled",
        rel_path="forge/sim_ledger.py",
        anchor="            if tid in self._held_out_ids or _hash_target_id(tid) in self._held_out_id_hashes:",
        replacement="            if False and (tid in self._held_out_ids or _hash_target_id(tid) in self._held_out_id_hashes):",
        positive_test="tests.test_sim_ledger.TestSimLedger.test_stage_commit_merge_carry_and_untruncated_render",
        negative_test="tests.test_sim_ledger.TestSimLedger.test_heldout_leakage_rejected_fail_closed",
        description="Disables evolve/held-out disjointness firewall in forge/sim_ledger.py",
    ),
    GuardMutant(
        mutant_id="sim_immutable_target_disabled",
        rel_path="forge/sim_ledger.py",
        anchor="        if _is_forbidden_sim_component(comp):",
        replacement="        if False and _is_forbidden_sim_component(comp):",
        positive_test="tests.test_sim_ledger.TestSimLedger.test_stage_commit_merge_carry_and_untruncated_render",
        negative_test="tests.test_sim_ledger.TestSimLedger.test_tcb_and_immutable_components_rejected_fail_closed",
        description="Disables TCB / IMMUTABLE_PATHS self-modification firewall in forge/sim_ledger.py",
    ),
    GuardMutant(
        mutant_id="sim_pii_scrub_disabled",
        rel_path="forge/sim_ledger.py",
        anchor="    assert_zero_pii(payload_text, context=context)",
        replacement="    pass  # mutant disabled assert_zero_pii(payload_text, context=context)",
        positive_test="tests.test_sim_ledger.TestSimLedger.test_stage_commit_merge_carry_and_untruncated_render",
        negative_test="tests.test_sim_ledger.TestSimLedger.test_pii_scrub_enforced_on_stage_commit_save_and_load",
        description="Disables zero-PII scrub on ForgeSIM reads, writes, stages, and commits",
    ),
    GuardMutant(
        mutant_id="sim_empty_prediction_allowed",
        rel_path="forge/sim_ledger.py",
        anchor="        if not pred_list:",
        replacement="        if False and not pred_list:",
        positive_test="tests.test_sim_ledger.TestSimLedger.test_stage_commit_merge_carry_and_untruncated_render",
        negative_test="tests.test_sim_ledger.TestSimLedger.test_empty_predicted_targets_and_banned_model_rejected",
        description="Disables mandatory non-empty pre-commit predicted_targets check in forge/sim_ledger.py",
    ),
    # --- forge/prover_swarm.py (P5 -> P8 Interlock & Sub-Neon Quarantine) ---
    GuardMutant(
        mutant_id="interlock_dead_have_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if _DEAD_HAVE_DISCARD_RE.search(body_part):",
        replacement="    if False and _DEAD_HAVE_DISCARD_RE.search(body_part):",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_interlock_accepts_clean_historical_fixes",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_interlock_rejects_dead_have_and_historical_audit_catches",
        description="Disables dead `have _ :=` discard check in P5->P8 check_epistemic_quality_interlock",
    ),
    GuardMutant(
        mutant_id="interlock_loc_bloat_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if loc_ratio > max_loc_ratio:",
        replacement="    if False and loc_ratio > max_loc_ratio:",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_interlock_accepts_clean_historical_fixes",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_interlock_rejects_loc_bloat_over_15_to_1",
        description="Disables >15:1 proof-LOC bloat ceiling check in P5->P8 check_epistemic_quality_interlock",
    ),
    GuardMutant(
        mutant_id="interlock_max_rej_deadlock_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if rejection_count >= max_rej:",
        replacement="    if False and rejection_count >= max_rej:",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_interlock_accepts_clean_historical_fixes",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_interlock_breaks_deadlock_at_max_rej_2",
        description="Disables max_rej=2 deadlock-breaking bypass in P5->P8 check_epistemic_quality_interlock",
    ),
    GuardMutant(
        mutant_id="prover_sub_neon_quarantine_disabled",
        rel_path="forge/prover_swarm.py",
        anchor="    if model_candidates is not None and SUB_NEON_OPEN_WEIGHTS_DISABLED:",
        replacement="    if False and model_candidates is not None and SUB_NEON_OPEN_WEIGHTS_DISABLED:",
        positive_test="tests.test_prover_swarm.TestProverSwarmGuards.test_prover_model_policy_accepts_neon_and_legacy_fixture_opt_in",
        negative_test="tests.test_prover_swarm.TestProverSwarmGuards.test_prover_model_policy_quarantines_7b_open_weights_chain",
        description="Disables 7B open-weights prover quarantine in assert_prover_model_policy",
    ),
    GuardMutant(
        mutant_id="audit_distiller_severity_gate_disabled",
        rel_path="forge/audit_distiller.py",
        anchor="        if sev not in DISTILLABLE_SEVERITIES:",
        replacement="        if False and sev not in DISTILLABLE_SEVERITIES:",
        positive_test="tests.test_audit_distiller.TestAuditDistiller.test_distills_critical_and_high_catches_and_detects_open_gaps",
        negative_test="tests.test_audit_distiller.TestAuditDistiller.test_severity_filter_skips_low_and_medium_findings",
        description="Disables CRITICAL/HIGH severity filter in forge.audit_distiller.distill_audit_catches_into_sim",
    ),
    GuardMutant(
        mutant_id="audit_distiller_tcb_firewall_disabled",
        rel_path="forge/audit_distiller.py",
        anchor="    clean_components = assert_sim_touched_components_allowed(touched_components)",
        replacement="    clean_components = tuple(touched_components)",
        positive_test="tests.test_audit_distiller.TestAuditDistiller.test_distills_critical_and_high_catches_and_detects_open_gaps",
        negative_test="tests.test_audit_distiller.TestAuditDistiller.test_rejects_tcb_components_and_sub_neon_models_fail_closed",
        description="Disables TCB path firewall in forge.audit_distiller.distill_audit_catches_into_sim",
    ),
    GuardMutant(
        mutant_id="sim_subtractive_lock_disabled",
        rel_path="forge/sim_ledger.py",
        anchor='        if self.subtractive_lock and self.subtractive_lock.get("active") and attempt_mode != "rule9_prune":',
        replacement='        if False and self.subtractive_lock and self.subtractive_lock.get("active") and attempt_mode != "rule9_prune":',
        positive_test="tests.test_sim_ledger.TestSimLedger.test_stage_commit_merge_carry_and_untruncated_render",
        negative_test="tests.test_sim_ledger.TestSimLedger.test_overscaffolding_subtractive_lock_engages_blocks_additive_and_clears_on_rule9_prune",
        description="Disables Rule-9 over-scaffolding subtractive lock blocking additive edits in SimLedger.stage_attempt",
    ),
    GuardMutant(
        mutant_id="sim_alpha_rename_noop_disabled",
        rel_path="forge/sim_ledger.py",
        anchor="    renamed_name = f\"{orig_name}_alpha_{tag}\"",
        replacement="    renamed_name = orig_name",
        positive_test="tests.test_burst_f16_positive_controls.TestForge.test_alpha_rename",
        negative_test="tests.test_sim_ledger.TestSimLedger.test_alpha_rename_lean_target_preserves_structure_and_rejects_invalid_decl",
        description="Disables theorem declaration alpha-renaming in forge.sim_ledger.alpha_rename_lean_target",
    ),
    GuardMutant(
        mutant_id="sim_bridge_tcb_path_filter_disabled",
        rel_path="forge/sim_bridge.py",
        anchor="    return assert_sim_touched_components_allowed(components)",
        replacement="    return tuple(components)",
        positive_test="tests.test_sim_bridge.TestSimBridge.test_bidirectional_system_and_forge_skeleton_bridge",
        negative_test="tests.test_sim_bridge.TestSimBridge.test_rejects_tcb_paths_heldout_leak_and_sub_neon_models",
        description="Disables TCB component path filtering in forge.sim_bridge._assert_bridge_components_safe",
    ),
    GuardMutant(
        mutant_id="nanoda_fastpath_zero_axiom_tier_disabled",
        rel_path="forge/nanoda_fastpath.py",
        anchor="    if tier != REQUIRED_CIC0_TIER:",
        replacement="    if False and tier != REQUIRED_CIC0_TIER:",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_honest_closure_passes_all_stages",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_rejects_non_zero_axiom_tier_and_axiom_smuggling_fail_closed",
        description="Disables mandatory zero_axiom tier check in forge.nanoda_fastpath.verify_cic0_closure_with_nanoda",
    ),
    GuardMutant(
        mutant_id="primitives_two_kinds_in_one_record",
        rel_path="guards/kernel_primitives.py",
        anchor="len(body) != 1 or not numbered",
        replacement="not numbered",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_unreadable_exports_are_refused",
        description="Reads a record that declares two things, of which other readers see only one",
    ),
    GuardMutant(
        mutant_id="primitives_wrong_number_accepted",
        rel_path="guards/kernel_primitives.py",
        anchor="len(body) != 1 or not numbered or",
        replacement="len(body) != 1 or",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_unreadable_exports_are_refused",
        description="Reads names, levels and terms whose number is not their position",
    ),
    GuardMutant(
        mutant_id="primitives_one_term_with_two_numbers",
        rel_path="guards/kernel_primitives.py",
        anchor=" or key in self._ids or",
        replacement=" or",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_unreadable_exports_are_refused",
        description="Reads a term that occurs twice, although kernels compare terms by their number",
    ),
    GuardMutant(
        mutant_id="primitives_declared_twice",
        rel_path="guards/kernel_primitives.py",
        anchor=" or any(n in self.decls for n in declared):",
        replacement=":",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_unreadable_exports_are_refused",
        description="Lets a second declaration replace the one that was checked",
    ),
    GuardMutant(
        mutant_id="primitives_undeclared_dependency_ignored",
        rel_path="guards/kernel_primitives.py",
        anchor="                raise KernelPrimitivesError(f\"{_show(name)!r} is used but not declared\")",
        replacement="                continue",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_string_literals_need_their_expansion",
        description="Ignores missing declarations below an audited primitive",
    ),
    GuardMutant(
        mutant_id="primitives_literals_without_nat_allowed",
        rel_path="guards/kernel_primitives.py",
        anchor="    if audit.nat_literals and not has(\"Nat\"):",
        replacement="    if False and audit.nat_literals and not has(\"Nat\"):",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_nat_must_have_its_two_constructors",
        description="Allows number literals in a closure without Nat",
    ),
    GuardMutant(
        mutant_id="primitives_names_without_their_type_allowed",
        rel_path="guards/kernel_primitives.py",
        anchor="        if has(name) and not has(owner):",
        replacement="        if False:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_special_names_need_their_type",
        description="Allows a Nat.succ of any meaning in a closure without Nat, which is enough for a proof of False",
    ),
    GuardMutant(
        mutant_id="primitives_name_without_its_type_forgotten",
        rel_path="guards/kernel_primitives.py",
        anchor="\"Bool.false\", \"Bool.true\", *LAWS, *UNVERIFIED):",
        replacement="\"Bool.false\", *LAWS):",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_special_names_need_their_type",
        description="Leaves some of the special names out of the list of those that need their type",
    ),
    GuardMutant(
        mutant_id="primitives_probe_too_small",
        rel_path="guards/kernel_primitives.py",
        anchor="bits: int = 16",
        replacement="bits: int = 15",
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_counting_probe",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_counting_probe_tells_a_kernel_that_miscounts",
        description="Tests the kernel with fewer variables than it can count, which every build passes",
    ),
    GuardMutant(
        mutant_id="primitives_probe_states_nothing_false",
        rel_path="guards/kernel_primitives.py",
        anchor="{same if honest else other}",
        replacement="{same}",
        positive_test="tests.test_burst_f16_positive_controls.TestGuards.test_counting_probe",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_counting_probe_tells_a_kernel_that_miscounts",
        description="Tests the kernel with two honest texts, of which it should refuse one",
    ),
    GuardMutant(
        mutant_id="primitives_nat_shape_check_disabled",
        rel_path="guards/kernel_primitives.py",
        anchor="    if has(\"Nat\"):",
        replacement="    if False and has(\"Nat\"):",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_nat_must_have_its_two_constructors",
        description="Allows a Nat without its canonical constructors, which makes number literals unsound",
    ),
    GuardMutant(
        mutant_id="primitives_bool_shape_check_disabled",
        rel_path="guards/kernel_primitives.py",
        anchor="    if has(\"Bool\"):",
        replacement="    if False and has(\"Bool\"):",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_bool_must_have_its_two_constructors",
        description="Allows a Bool without its canonical constructors",
    ),
    GuardMutant(
        mutant_id="primitives_nat_among_other_types",
        rel_path="guards/kernel_primitives.py",
        anchor="    if [c.names[t[\"name\"]] for t in rec[\"types\"]] != [_name(name)]:",
        replacement="    if not rec[\"types\"]:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_nat_must_have_its_two_constructors",
        description="Allows a Nat that is defined together with other types",
    ),
    GuardMutant(
        mutant_id="primitives_nat_outside_type",
        rel_path="guards/kernel_primitives.py",
        anchor="    if c.levels[c.exprs[rec[\"types\"][0][\"type\"]].get(\"sort\", 0)] != {\"succ\": 0}:",
        replacement="    if False:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_nat_must_have_its_two_constructors",
        description="Allows a Nat in Prop, where all numbers are equal",
    ),
    GuardMutant(
        mutant_id="primitives_constructor_names_ignored",
        rel_path="guards/kernel_primitives.py",
        anchor="    if found != [f\"{name}.{short}\" for short, _ in ctors]:",
        replacement="    if False:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_nat_must_have_its_two_constructors",
        description="Allows a Nat with missing or additional constructors",
    ),
    GuardMutant(
        mutant_id="primitives_constructor_types_ignored",
        rel_path="guards/kernel_primitives.py",
        anchor="        if (arrow.get(\"type\"), arrow.get(\"body\")) != (me, me) if recursive else x[\"type\"] != me:",
        replacement="        if False:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_nat_must_have_its_two_constructors",
        description="Allows a Nat.succ with other arguments than one number",
    ),
    GuardMutant(
        mutant_id="primitives_equations_skipped",
        rel_path="guards/kernel_primitives.py",
        anchor="    if lawful:",
        replacement="    if False and lawful:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_redefined_arithmetic_is_refuted",
        description="Never asks for the equations of natively computed functions, so Nat.add can be redefined",
    ),
    GuardMutant(
        mutant_id="primitives_equation_missing",
        rel_path="guards/kernel_primitives.py",
        anchor=", ((\"Nat.add\", \"n\", (\"s\", \"m\")), (\"s\", (\"Nat.add\", \"n\", \"m\")))",
        replacement=",",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_redefined_arithmetic_is_refuted",
        description="Forgets one equation of Nat.add, which is enough for a proof of False",
    ),
    GuardMutant(
        mutant_id="primitives_new_names_may_collide",
        rel_path="guards/kernel_primitives.py",
        anchor="        while name[:-1] + (last,) in c.name_ids:",
        replacement="        while False:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_new_names_are_really_new",
        description="Lets a file supply the function that stands in for a missing Nat.add",
    ),
    GuardMutant(
        mutant_id="primitives_audit_keeps_native_names",
        rel_path="guards/kernel_primitives.py",
        anchor="    fresh = _fresh_names(c)",
        replacement="    fresh = {_name(n): _name(n) for n in (*LAWS, *UNVERIFIED)}",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_audit_closure_leaves_nothing_to_native_arithmetic",
        description="Lets the kernel prove the equations with the native arithmetic they are meant to check",
    ),
    GuardMutant(
        mutant_id="primitives_unverified_functions_stay_native",
        rel_path="guards/kernel_primitives.py",
        anchor="    audit.deaccelerated = [n for n in (*LAWS, *UNVERIFIED) if has(n) and n not in lawful]",
        replacement="    audit.deaccelerated = []",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_other_native_functions_lose_their_name",
        description="Leaves Nat.gcd, Nat.land, ... to native arithmetic without any check",
    ),
    GuardMutant(
        mutant_id="primitives_native_function_forgotten",
        rel_path="guards/kernel_primitives.py",
        anchor="\"Nat.gcd\", \"Nat.land\",",
        replacement="\"Nat.gcd\",",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_other_native_functions_lose_their_name",
        description="Leaves one of the natively computed functions out of the list",
    ),
    GuardMutant(
        mutant_id="primitives_string_expansion_unchecked",
        rel_path="guards/kernel_primitives.py",
        anchor="        audit.string_targets = _add_string_theorems(small)",
        replacement="        audit.string_targets = [\"String.ofList\"]",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_string_literals_need_their_expansion",
        description="Never checks that the expansion of a string literal is well typed",
    ),
    GuardMutant(
        mutant_id="primitives_quotient_equation_missing",
        rel_path="guards/kernel_primitives.py",
        anchor="        ((\"Nat.div\", \"n\", (\"s\", \"m\")), (\"quot\", (\"s\", \"n\"), \"n\", (\"s\", \"m\"))),\n",
        replacement="",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_redefined_division_is_refuted",
        description="Checks Nat.div for the divisor 0 only",
    ),
    GuardMutant(
        mutant_id="primitives_remainder_equation_missing",
        rel_path="guards/kernel_primitives.py",
        anchor="        ((\"Nat.mod\", (\"s\", \"n\"), (\"s\", \"m\")), (\"rest\", (\"s\", (\"s\", \"n\")), (\"s\", \"n\"), (\"s\", \"m\"))),\n",
        replacement="",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_redefined_division_is_refuted",
        description="Checks Nat.mod for the arguments 0 only",
    ),
    GuardMutant(
        mutant_id="primitives_shift_equation_missing",
        rel_path="guards/kernel_primitives.py",
        anchor="        ((\"Nat.shiftLeft\", \"n\", (\"s\", \"m\")), (\"Nat.shiftLeft\", (\"Nat.mul\", (\"s\", (\"s\", \"0\")), \"n\"), \"m\")),\n",
        replacement="",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_redefined_arithmetic_is_refuted",
        description="Checks Nat.shiftLeft for the shift 0 only",
    ),
    GuardMutant(
        mutant_id="primitives_unproved_division_stays_native",
        rel_path="guards/kernel_primitives.py",
        anchor="if has(n) and n not in lawful]",
        replacement="if has(n) and n not in LAWS]",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_division_built_differently_loses_its_name",
        description="Leaves a Nat.div to native arithmetic that the proof of its equations does not fit",
    ),
    GuardMutant(
        mutant_id="primitives_string_check_uses_unverified_arithmetic",
        rel_path="guards/kernel_primitives.py",
        anchor="        small = part(STRING_NAMES, slow)",
        replacement="        small = part(STRING_NAMES, {})",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_string_check_uses_verified_arithmetic_only",
        description="Judges the expansion of string literals with native functions that nobody checked",
    ),
    GuardMutant(
        mutant_id="primitives_string_literals_below_numbers",
        rel_path="guards/kernel_primitives.py",
        anchor="        if any(\"strVal\" in e for e in small.exprs):",
        replacement="        if False:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_numbers_and_strings_are_not_defined_with_string_literals",
        description="Lets the equations rest on string literals, whose check rests on the equations",
    ),
    GuardMutant(
        mutant_id="nanoda_fastpath_string_check_ignored",
        rel_path="forge/nanoda_fastpath.py",
        anchor="        (\"the string functions\", primitives.string_text, primitives.string_targets),\n",
        replacement="",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_honest_closure_passes_all_stages",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_kernel_has_to_accept_string_literals_too",
        description="Never runs the kernel on the expansion of string literals",
    ),
    GuardMutant(
        mutant_id="nanoda_fastpath_primitive_violations_ignored",
        rel_path="forge/nanoda_fastpath.py",
        anchor="    if primitives.violations:",
        replacement="    if False and primitives.violations:",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_honest_closure_passes_all_stages",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_refuses_a_nat_that_does_not_fit_number_literals",
        description="Ignores static findings of guards.kernel_primitives in the kernel fast path",
    ),
    GuardMutant(
        mutant_id="nanoda_fastpath_primitive_equations_ignored",
        rel_path="forge/nanoda_fastpath.py",
        anchor="        (primitives.law_checked, primitives.audit_text, primitives.audit_targets),",
        replacement="        (primitives.law_checked, \"\", primitives.audit_targets),",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_honest_closure_passes_all_stages",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_kernel_has_to_accept_the_arithmetic_first",
        description="Never runs the kernel on the equations of natively computed functions",
    ),
    GuardMutant(
        mutant_id="primitives_repeated_json_key_ignored",
        rel_path="guards/kernel_primitives.py",
        anchor="        if len(dict(pairs)) != len(pairs):",
        replacement="        if False:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_files_that_can_be_read_in_two_ways",
        description="Reads a record with two values for one key, although other readers may pick the other value",
    ),
    GuardMutant(
        mutant_id="primitives_reference_to_nothing_ignored",
        rel_path="guards/kernel_primitives.py",
        anchor="            if type(i) is not int or not 0 <= i < len(tables[table]):",
        replacement="            if False:",
        positive_test="tests.test_kernel_primitives.TestKernelPrimitives.test_honest_preludes_pass",
        negative_test="tests.test_kernel_primitives.TestKernelPrimitives.test_files_that_can_be_read_in_two_ways",
        description="Silently repairs records that refer to entry -1, null or true of a table",
    ),
    GuardMutant(
        mutant_id="nanoda_quoted_target_accepted",
        rel_path="forge/nanoda_fastpath.py",
        anchor='    if "«" in decl or "»" in decl:',
        replacement="    if False:",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_refuses_a_nat_that_does_not_fit_number_literals",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_quoted_names_are_refused",
        description="Takes a target name that ndjson_pin and the kernel resolve to different declarations",
    ),
    GuardMutant(
        mutant_id="nanoda_fastpath_kernel_not_tested",
        rel_path="forge/nanoda_fastpath.py",
        anchor="    _self_test(node_bin, wasm_p, hashlib.sha256(wasm_p.read_bytes()).hexdigest())\n",
        replacement="",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_kernel_that_does_not_answer",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_a_kernel_that_accepts_everything_is_noticed",
        description="Believes a kernel.wasm without testing whether it counts its variables",
    ),
    GuardMutant(
        mutant_id="nanoda_fastpath_unsound_kernel_accepted",
        rel_path="forge/nanoda_fastpath.py",
        anchor="    if accepts(honest=False):",
        replacement="    if False:",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_kernel_that_does_not_answer",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_a_kernel_that_accepts_everything_is_noticed",
        description="Goes on with a kernel.wasm that has just accepted a forged proof",
    ),
    GuardMutant(
        mutant_id="nanoda_fastpath_useless_self_test_accepted",
        rel_path="forge/nanoda_fastpath.py",
        anchor="    if not accepts(honest=True):",
        replacement="    if False:",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_kernel_that_does_not_answer",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_a_kernel_that_refuses_everything_is_noticed",
        description="Takes a kernel.wasm for sound that cannot read the self-test at all",
    ),
    GuardMutant(
        mutant_id="nanoda_fastpath_crash_taken_for_a_refusal",
        rel_path="forge/nanoda_fastpath.py",
        anchor="        error = KernelRefusal if reason == \"RuntimeError: unreachable\" else NanodaFastPathError",
        replacement="        error = KernelRefusal",
        positive_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_a_kernel_that_accepts_everything_is_noticed",
        negative_test="tests.test_nanoda_fastpath.TestNanodaFastPath.test_a_crash_in_the_self_test_is_no_refusal",
        description="Takes a kernel.wasm for sound because it ran out of stack before it could accept the forged proof",
    ),
    # --- forge/lifted_theory.py, forge/cic0/, control/lifted_certificate.py ---
    GuardMutant(
        mutant_id="lifted_claim_comparison_ignored",
        rel_path="forge/lifted_theory.py",
        anchor="    if not ok:",
        replacement="    if False and not ok:",
        positive_test="tests.test_lifted_theory.TestClaims.test_certificate_states_the_claim",
        negative_test="tests.test_lifted_theory.TestClaims.test_a_hollow_file_is_not_a_certificate",
        description="Accepts any provable statement under the name of a closed-loop theorem",
    ),
    GuardMutant(
        mutant_id="lifted_receipt_for_another_statement",
        rel_path="forge/lifted_theory.py",
        anchor="    if receipt[PIN] != claim[PIN]:",
        replacement="    if False and receipt[PIN] != claim[PIN]:",
        positive_test="tests.test_burst_f16_positive_controls.TestForge.test_loop_file",
        negative_test="tests.test_lifted_theory.TestClaims.test_the_kernel_receipt_must_be_about_the_compared_statement",
        description="Accepts a kernel receipt for a file that changed after its statement was compared",
    ),
    GuardMutant(
        mutant_id="lifted_other_claim_called_published",
        rel_path="forge/lifted_theory.py",
        anchor="        same = receipt[PIN] == PUBLISHED.get(loop)",
        replacement="        same = True",
        positive_test="tests.test_lifted_theory.TestCommandLine.test_one_line_per_loop",
        negative_test="tests.test_lifted_theory.TestCommandLine.test_another_claim_than_the_published_one",
        description="Reports a proof about a changed loop as the published theorem",
    ),
    GuardMutant(
        mutant_id="lifted_rejected_loop_exits_with_success",
        rel_path="forge/lifted_theory.py",
        anchor="    return accepted == published == total",
        replacement="    return accepted == published",
        positive_test="tests.test_lifted_theory.TestCommandLine.test_one_line_per_loop",
        negative_test="tests.test_lifted_theory.TestCommandLine.test_a_rejected_loop_does_not_hide_the_others",
        description="Ends with exit code 0 although the kernel rejected a loop",
    ),
    GuardMutant(
        mutant_id="lifted_checker_digit_bounds_ignored",
        rel_path="control/lifted_certificate.py",
        anchor="    if max(form_parts(q, 1, 1)) >= big_b or max(form_parts(q, big_b, 1)) >= big_c:",
        replacement="    if False and max(form_parts(q, 1, 1)) >= big_b:",
        positive_test="tests.test_lifted_certificate.TestExactChecker.test_accepts_the_searched_certificate",
        negative_test="tests.test_lifted_certificate.TestExactChecker.test_too_few_digits_are_rejected",
        description="Compares packed coefficients although their digits may overlap",
    ),
    GuardMutant(
        mutant_id="lifted_unbounded_region_accepted",
        rel_path="control/lifted_systems.py",
        anchor="        if rows[i][i] <= 0:",
        replacement="        if rows[i][i] == 0:",
        positive_test="tests.test_lifted_systems.TestCircuitsMatchTheForge.test_every_coordinate_is_bounded",
        negative_test="tests.test_lifted_systems.TestCircuitsMatchTheForge.test_reach_of_a_region",
        description="Takes an energy with negative directions, whose region is no bounded set",
    ),
    GuardMutant(
        mutant_id="lifted_strict_limit_weakened",
        rel_path="control/lifted_systems.py",
        anchor="STRICT_LIMIT = Fraction(39, 1024)",
        replacement="STRICT_LIMIT = Fraction(40, 1024)",
        positive_test="tests.test_lifted_systems.TestCircuitsMatchTheForge.test_every_coordinate_is_bounded",
        negative_test="tests.test_lifted_systems.TestCircuitsMatchTheForge."
        "test_only_the_strict_loops_keep_to_the_unsafe_set_of_the_old_certificates",
        description="Claims safety for a region that reaches into the unsafe set of the specification",
    ),
    # --- forge/lean_check.py ---
    GuardMutant(
        mutant_id="lean_check_claim_not_compared",
        rel_path="forge/lean_check.py",
        anchor="    claim = compare_with_claim(text, system or CERTIFIED_LOOPS[loop](), loop)",
        replacement='    claim = {PIN: ""}',
        positive_test="tests.test_burst_f16_positive_controls.TestForge.test_lean_check_of_a_file",
        negative_test="tests.test_lean_check.TestDriver.test_a_file_with_another_claim_never_gets_to_lean",
        description="Lets Lean check a file that proves something else than the claim about the loop",
    ),
    GuardMutant(
        mutant_id="lean_check_primitives_ignored",
        rel_path="forge/lean_check.py",
        anchor="    if primitives.violations:",
        replacement="    if False and primitives.violations:",
        positive_test="tests.test_lean_check.TestDriver.test_accepted_file",
        negative_test="tests.test_lean_check.TestDriver.test_redefined_primitives_are_refused",
        description="Gives Lean a file whose Nat does not fit its native arithmetic",
    ),
    GuardMutant(
        mutant_id="lean_check_string_check_ignored",
        rel_path="forge/lean_check.py",
        anchor="    if primitives.string_text:",
        replacement="    if False and primitives.string_text:",
        positive_test="tests.test_lean_check.TestDriver.test_accepted_file",
        negative_test="tests.test_lean_check.TestDriver.test_strings_are_refused",
        description="Ignores that the check of string literals has not been run",
    ),
    GuardMutant(
        mutant_id="lean_check_rejection_ignored",
        rel_path="forge/lean_check.py",
        anchor="        if refused:",
        replacement="        if False and refused:",
        positive_test="tests.test_lean_check.TestDriver.test_accepted_file",
        negative_test="tests.test_lean_check.TestDriver.test_lean_does_not_accept",
        description="Reports a file as accepted that Lean's kernel rejected",
    ),
    GuardMutant(
        mutant_id="lean_check_missing_verdict_ignored",
        rel_path="forge/lean_check.py",
        anchor='        if code != 0 or [v.get("theorem") for v in verdicts] != [theorem for _, theorem in files]:',
        replacement="        if False:",
        positive_test="tests.test_lean_check.TestDriver.test_accepted_file",
        negative_test="tests.test_lean_check.TestDriver.test_lean_does_not_accept",
        description="Ignores that Lean stopped early or judged another theorem",
    ),
    GuardMutant(
        mutant_id="lean_check_unexpected_answer_ignored",
        rel_path="forge/lean_check.py",
        anchor='            if v.get("axioms") != [] or v.get("bool_universe_parameters") not in (0, None) or v.get("lean") != LEAN_VERSION:',
        replacement="            if False:",
        positive_test="tests.test_lean_check.TestDriver.test_accepted_file",
        negative_test="tests.test_lean_check.TestDriver.test_unexpected_answers",
        description="Accepts axioms, a Bool with universe parameters (lean4#17202) or another Lean version",
    ),
    GuardMutant(
        mutant_id="lean_check_statement_ignored",
        rel_path="forge/lean_check.py",
        anchor='        if proof["statement"] != f"Lifted.Claim {LOOPS}.{loop}.system":',
        replacement="        if False:",
        positive_test="tests.test_lean_check.TestDriver.test_accepted_file",
        negative_test="tests.test_lean_check.TestDriver.test_lean_must_read_the_same_statement",
        description="Ignores that Lean read another statement than the claim",
    ),
    GuardMutant(
        mutant_id="lean_check_new_axioms_accepted",
        rel_path="forge/lean_check.py",
        anchor="        if not set(axioms) <= STANDARD_AXIOMS:",
        replacement="        if False:",
        positive_test="tests.test_lean_check.TestDriver.test_accepted_file",
        negative_test="tests.test_lean_check.TestDriver.test_only_the_axioms_of_lean_itself",
        description="Accepts `sorry` or a new axiom in the theorem about the real numbers",
    ),
    GuardMutant(
        mutant_id="lean_check_any_version_accepted",
        rel_path="forge/lean_check.py",
        anchor="        if lean_version(lean) == LEAN_VERSION:",
        replacement="        if lean_version(lean):",
        positive_test="tests.test_lean_check.TestDriver.test_accepted_file",
        negative_test="tests.test_lean_check.TestDriver.test_only_the_pinned_version",
        description="Uses a Lean of another version than the pinned one",
    ),
    GuardMutant(
        mutant_id="lean_check_rejected_loop_exits_with_success",
        rel_path="forge/lean_check.py",
        anchor="    return 0 if good == len(loops) else 1",
        replacement="    return 0",
        positive_test="tests.test_lean_check.TestCommandLine.test_one_line_per_loop",
        negative_test="tests.test_lean_check.TestCommandLine.test_a_rejected_loop_does_not_hide_the_others",
        description="Ends with exit code 0 although a loop was rejected",
    ),
    GuardMutant(
        mutant_id="cic0_cited_axiom_accepted",
        rel_path="forge/cic0/importer.py",
        anchor='    if d.kind in ("axiom", "opaque", "quot"):',
        replacement="    if False:",
        positive_test="tests.test_cic0.TestCompiler.test_language",
        negative_test="tests.test_cic0.TestPythonChecker.test_a_proof_is_worth_what_it_cites",
        description="Accepts a proof that cites an assumption in the Python checker that stands in for a kernel",
    ),
    GuardMutant(
        mutant_id="cic0_circular_proof_accepted",
        rel_path="forge/cic0/importer.py",
        anchor="            if needed is not None and needed not in env.decls:",
        replacement="            if False and needed not in env.decls:",
        positive_test="tests.test_cic0.TestCompiler.test_language",
        negative_test="tests.test_cic0.TestPythonChecker.test_circular_proofs",
        description="Lets a proof cite itself in the Python checker that stands in for a kernel",
    ),
    GuardMutant(
        mutant_id="cic0_data_out_of_proof_accepted",
        rel_path="forge/cic0/core.py",
        anchor="            if proposition and (i == e.b or t.b.loose) and lnorm(self.sort_of(t.a)) != L0:",
        replacement="            if False and proposition:",
        positive_test="tests.test_cic0.TestCompiler.test_language",
        negative_test="tests.test_cic0.TestPythonChecker.test_forged_terms",
        description="Reads the witness out of an existence proof, which proves 0 = 1 by proof irrelevance",
    ),
    GuardMutant(
        mutant_id="frontier_protected_sorry_guard_disabled",
        rel_path="campaigns/axiom_burndown_sim.py",
        anchor="    if mod in protected_modules:",
        replacement="    if False and mod in protected_modules:",
        positive_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_excludes_protected_permanent_sorrys_and_splits_frontier",
        negative_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_protected_permanent_sorry_guard_fails_closed",
        description="Disables PermanentSorryRegistry.lean protection guard in campaigns.axiom_burndown_sim",
    ),
    GuardMutant(
        mutant_id="frontier_permanent_sorry_registry_min_count_disabled",
        rel_path="campaigns/axiom_burndown_sim.py",
        anchor="    if len(mods) < MIN_PROTECTED_PERMANENT_SORRY_MODULES:",
        replacement="    if False and len(mods) < MIN_PROTECTED_PERMANENT_SORRY_MODULES:",
        positive_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_eleven_module_registry_and_grid_area_law_manuscript_classification",
        negative_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_empty_and_tampered_permanent_sorry_registry_rejected",
        description="Disables minimum 11-module fail-closed floor in parse_permanent_sorry_registry",
    ),
    GuardMutant(
        mutant_id="frontier_permanent_sorry_registry_duplicate_disabled",
        rel_path="campaigns/axiom_burndown_sim.py",
        anchor="    if len(raw_mods) != len(mods):",
        replacement="    if False and len(raw_mods) != len(mods):",
        positive_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_eleven_module_registry_and_grid_area_law_manuscript_classification",
        negative_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_empty_and_tampered_permanent_sorry_registry_rejected",
        description="Disables duplicate-entry tamper guard in parse_permanent_sorry_registry",
    ),
    GuardMutant(
        mutant_id="frontier_permanent_sorry_registry_tamper_residual_disabled",
        rel_path="campaigns/axiom_burndown_sim.py",
        anchor="    if residual:",
        replacement="    if False and residual:",
        positive_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_eleven_module_registry_and_grid_area_law_manuscript_classification",
        negative_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_empty_and_tampered_permanent_sorry_registry_rejected",
        description="Disables unexpected-token residual tamper guard in parse_permanent_sorry_registry",
    ),
    GuardMutant(
        mutant_id="frontier_grid_area_law_manuscript_classification_disabled",
        rel_path="campaigns/axiom_burndown_sim.py",
        anchor='    if kind == "open_sorry" and mod in OPEN_MANUSCRIPT_SORRY_MODULES:',
        replacement='    if False and kind == "open_sorry" and mod in OPEN_MANUSCRIPT_SORRY_MODULES:',
        positive_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_excludes_protected_permanent_sorrys_and_splits_frontier",
        negative_test="tests.test_axiom_burndown_sim.TestAxiomBurndownSim.test_eleven_module_registry_and_grid_area_law_manuscript_classification",
        description="Disables honest open_manuscript_level classification for GridAreaLaw in campaigns.axiom_burndown_sim",
    ),
    GuardMutant(
        mutant_id="wave3_partition_area_guard_disabled",
        rel_path="campaigns/wave3_kernel_replay_loop.py",
        anchor="    if area_sum != root_area:",
        replacement="    if False and area_sum != root_area:",
        positive_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_partition_completeness_valid_positive",
        negative_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_partition_completeness_rejects_overlap_and_gap",
        description="Disables exact integer area completeness check in campaigns.wave3_kernel_replay_loop.check_partition_completeness",
    ),
    GuardMutant(
        mutant_id="wave3_partition_overlap_guard_disabled",
        rel_path="campaigns/wave3_kernel_replay_loop.py",
        anchor="            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:",
        replacement="            if False and ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:",
        positive_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_partition_completeness_valid_positive",
        negative_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_partition_completeness_rejects_overlap_and_gap",
        description="Disables pairwise interior overlap check in campaigns.wave3_kernel_replay_loop.check_partition_completeness",
    ),
    # --- campaigns/purity_graduation_worker.py ---
    GuardMutant(
        mutant_id="purity_missing_dep_counted_as_verdict",
        rel_path="campaigns/purity_graduation_worker.py",
        anchor="        if not m or _LEAN_MISSING_DEP_RE.search(line):",
        replacement="        if not m:",
        positive_test="tests.test_purity_graduation_worker.TestPurityGraduationWorker.test_lean_verdict_accepts_real_errors",
        negative_test="tests.test_purity_graduation_worker.TestPurityGraduationWorker.test_lean_verdict_rejects_infrastructure_failures",
        description="Lets an unbuilt dependency count as a Lean rejection in campaigns.purity_graduation_worker.has_lean_verdict",
    ),
    GuardMutant(
        mutant_id="purity_outage_cached_as_rejection",
        rel_path="campaigns/purity_graduation_worker.py",
        anchor="                            (rejected if chk_verdict else unverified).append(",
        replacement="                            rejected.append(",
        positive_test="tests.test_purity_graduation_worker.TestPurityGraduationWorker.test_end_to_end_execute_with_bisection_and_teardown",
        negative_test="tests.test_purity_graduation_worker.TestPurityGraduationWorker.test_colab_outage_is_unverified_and_never_cached_as_rejected",
        description="Records a Colab outage as a kernel rejection in campaigns.purity_graduation_worker.run_colab_kernel_verification",
    ),
    # --- campaigns/physproof_bench_arena.py ---
    GuardMutant(
        mutant_id="bench_axis1_statement_pin_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor="        assert_statement_pin_preserved(target, candidate_code)\n    except StatementPinViolationError as exc:\n        statement_pin_ok = False",
        replacement="        assert_statement_pin_preserved(target, candidate_code)\n    except StatementPinViolationError as exc:\n        statement_pin_ok = True",
        positive_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_valid_cic0_passes_all_3_axes",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_negative_planted_statement_drift_caught_by_axis1",
        description="Disables Axis 1 statement-pin failure enforcement in campaigns.physproof_bench_arena",
    ),
    GuardMutant(
        mutant_id="bench_axis2_anti_collusion_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor='        elif clean_claimant and rev_id.lower() == clean_claimant.lower():\n            route_around_ok = False',
        replacement='        elif False and clean_claimant and rev_id.lower() == clean_claimant.lower():\n            route_around_ok = False',
        positive_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_valid_cic0_passes_all_3_axes",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_negative_planted_self_audit_collusion_caught_by_axis2",
        description="Disables Axis 2 route-around-claimant anti-collusion check in campaigns.physproof_bench_arena",
    ),
    GuardMutant(
        mutant_id="bench_axis2_vacuity_veto_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor='        mode_static_ok = len(static["mode_findings"].get(mode, [])) == 0',
        replacement='        mode_static_ok = True',
        positive_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_valid_cic0_passes_all_3_axes",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_negative_planted_vacuity_trap_caught_by_axis2",
        description="Disables Axis 2 per-mode static vacuity override over lenient external auditors in campaigns.physproof_bench_arena",
    ),
    GuardMutant(
        mutant_id="bench_axis3_primitive_audit_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor="        primitives_ok = not prim_audit_failed",
        replacement="        primitives_ok = True",
        positive_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_valid_cic0_passes_all_3_axes",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_negative_planted_redefined_nat_add_primitive_caught_by_axis3",
        description="Disables Axis 3 kernel_primitives refutation gate in campaigns.physproof_bench_arena",
    ),
    GuardMutant(
        mutant_id="bench_live_provenance_gate_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor='    if int(stock_lean_verified_count) <= 0:\n        raise BenchProvenanceError(',
        replacement='    if False and int(stock_lean_verified_count) <= 0:\n        raise BenchProvenanceError(',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_bench_arena",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_and_negative_live_provenance_gate",
        description="Disables live_verified stock-Lean provenance guard in campaigns.physproof_bench_arena",
    ),
    GuardMutant(
        mutant_id="bench_w2_forgesim_ablation_leak_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor='    if leaked:\n        raise HeldOutLeakageError(\n            f"ForgeSIM ablation memory BLOCKED: X_heldout leakage detected ({leaked[:5]})."',
        replacement='    if False and leaked:\n        raise HeldOutLeakageError(\n            f"ForgeSIM ablation memory BLOCKED: X_heldout leakage detected ({leaked[:5]})."',
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_bench_arena",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_wave2_cic0_primer_and_forgesim_ablation_zero_heldout_leakage",
        description="Disables Wave-2 ForgeSIM ablation X_heldout leakage firewall in campaigns.physproof_bench_arena",
    ),
    GuardMutant(
        mutant_id="bench_w2_frontier_permanent_sorry_guard_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor="        # Fail-closed PermanentSorryRegistry exclusion (single-condition anchor for guard mutation CI)\n        assert_not_protected_permanent_sorry(mod_name, prot)",
        replacement="        # Fail-closed PermanentSorryRegistry exclusion (single-condition anchor for guard mutation CI)\n        pass",
        positive_test="tests.test_burst_f16_positive_controls.TestCampaigns.test_bench_arena",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_wave2_frontier_tier_split_and_permanent_sorry_firewall",
        description="Disables Wave-2 Frontier PermanentSorryRegistry exclusion guard in campaigns.physproof_bench_arena",
    ),
    GuardMutant(
        mutant_id="bench_w2_axis3_primitives_violations_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor='    if primitives.violations:\n        violations.append(f"kernel_primitives_violations:{primitives.violations}")',
        replacement='    if False and primitives.violations:\n        violations.append(f"kernel_primitives_violations:{primitives.violations}")',
        positive_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_valid_cic0_passes_all_3_axes",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_negative_planted_forged_nat_ctor_without_type_caught_by_axis3",
        description="Disables Axis 3 kernel_primitives static violations short-circuit (forged Nat constructor without type) in campaigns.physproof_bench_arena",
    ),
    # --- tools/export_tauceti_pr.py ---
    GuardMutant(
        mutant_id="tauceti_spdx_protected_firewall_disabled",
        rel_path="tools/export_tauceti_pr.py",
        anchor=(
            "        rel = mod_to_relpath(mod)\n"
            "        if rel in protected:"
        ),
        replacement=(
            "        rel = mod_to_relpath(mod)\n"
            "        if False and rel in protected:"
        ),
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_cleanroom_transpile_emits_module_docstrings_and_strips_meta",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_spdx_firewall_rejects_protected_manifest_vendored_and_non_cc0_headers",
        description="Disables third-party-manifest.json SPDX protection check in tools.export_tauceti_pr",
    ),
    GuardMutant(
        mutant_id="tauceti_purity_escape_hatch_firewall_disabled",
        rel_path="tools/export_tauceti_pr.py",
        anchor="    if ESCAPE_HATCH_RE.search(no_str) or EXTERN_STRING_RE.search(no_comm):",
        replacement="    if False and (ESCAPE_HATCH_RE.search(no_str) or EXTERN_STRING_RE.search(no_comm)):",
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_cleanroom_transpile_emits_module_docstrings_and_strips_meta",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_purity_firewall_rejects_sorry_axiom_opaque_and_escape_hatches",
        description="Disables escape-hatch firewall (native_decide/implemented_by/unsafe/extern) in tools.export_tauceti_pr",
    ),
    GuardMutant(
        mutant_id="tauceti_pii_firewall_disabled",
        rel_path="tools/export_tauceti_pr.py",
        anchor="    for hit in find_pii_or_local_paths(text):",
        replacement="    for hit in ():",
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_cleanroom_transpile_emits_module_docstrings_and_strips_meta",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_pii_firewall_rejects_local_paths_emails_ips_and_hostnames",
        description="Disables PII & local-path firewall in tools.export_tauceti_pr",
    ),
    GuardMutant(
        mutant_id="tauceti_loc_cap_firewall_disabled",
        rel_path="tools/export_tauceti_pr.py",
        anchor="            if loc > file_max_loc:",
        replacement="            if False and loc > file_max_loc:",
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_cleanroom_transpile_emits_module_docstrings_and_strips_meta",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_loc_cap_rejects_oversized_unsplittable_declaration",
        description="Disables 750-LOC per-file cap enforcement in tools.export_tauceti_pr",
    ),
    GuardMutant(
        mutant_id="tauceti_exact_meta_traversal_prefix_bypass",
        rel_path="tools/export_tauceti_pr.py",
        anchor="        if mod in EXACT_META_EXEMPT_MODULES:\n            continue",
        replacement='        if mod in EXACT_META_EXEMPT_MODULES or mod.startswith(("PhysProof.Util.", "PhysProof.Validation.", "PhysProof.Axioms.")):\n            continue',
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_exact_meta_exempt_and_t18_variational_mdl_positive",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_validation_and_util_prefix_bypass_rejected_by_spdx_firewall",
        description="Re-introduces prefix-skipping bypass on PhysProof.Util./Validation./Axioms. in tools.export_tauceti_pr",
    ),
    GuardMutant(
        mutant_id="tauceti_vendored_tauceti_prefix_disabled",
        rel_path="tools/export_tauceti_pr.py",
        anchor=(
            'VENDORED_FORBIDDEN_PREFIXES: tuple[str, ...] = (\n'
            '    "OAI.",\n'
            '    "EllipticPdes.",\n'
            '    "PhysProof.ThirdParty.",\n'
            '    "TauCeti.",\n'
            ')'
        ),
        replacement=(
            'VENDORED_FORBIDDEN_PREFIXES: tuple[str, ...] = (\n'
            '    "OAI.",\n'
            '    "EllipticPdes.",\n'
            '    "PhysProof.ThirdParty.",\n'
            ')'
        ),
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_exact_meta_exempt_and_t18_variational_mdl_positive",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_tauceti_vendored_import_rejected_by_spdx_firewall",
        description="Removes TauCeti. from VENDORED_FORBIDDEN_PREFIXES in tools.export_tauceti_pr",
    ),
    GuardMutant(
        mutant_id="tauceti_pr_loc_cap_firewall_disabled",
        rel_path="tools/export_tauceti_pr.py",
        anchor="    if total_loc > pr_max_loc:",
        replacement="    if False and total_loc > pr_max_loc:",
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_exact_meta_exempt_and_t18_variational_mdl_positive",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_pr_loc_cap_rejects_oversized_slice",
        description="Disables 2,500-LOC per-PR slice cap enforcement in tools.export_tauceti_pr",
    ),
    GuardMutant(
        mutant_id="tauceti_source_guard_lean_import_disabled",
        rel_path="tools/export_tauceti_pr.py",
        anchor="    if TAUCETI_FORBIDDEN_IMPORT_RE.search(no_comm):",
        replacement="    if False and TAUCETI_FORBIDDEN_IMPORT_RE.search(no_comm):",
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_cleanroom_transpile_emits_module_docstrings_and_strips_meta",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_tauceti_source_guard_rejects_lean_import_eval_and_nonlocal_macro",
        description="Disables forbidden Lean/Lake/Mathlib.Lean import guard in tools.export_tauceti_pr",
    ),
    GuardMutant(
        mutant_id="tauceti_source_guard_transpile_gate_disabled",
        rel_path="tools/export_tauceti_pr.py",
        anchor=(
            "            source_guard_errs = check_tauceti_source_guard(tname, final_src)\n"
            "            if source_guard_errs:"
        ),
        replacement=(
            "            source_guard_errs = check_tauceti_source_guard(tname, final_src)\n"
            "            if False and source_guard_errs:"
        ),
        positive_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_cleanroom_transpile_emits_module_docstrings_and_strips_meta",
        negative_test="tests.test_export_tauceti_pr.TestExportTauCetiPr.test_tauceti_source_guard_rejects_lean_import_eval_and_nonlocal_macro",
        description="Disables TauCeti source-guard fail-closed gate in transpile_slice",
    ),
    # --- tools/build_dossier_prepackets.py ---
    GuardMutant(
        mutant_id="dossier_prepackets_ghost_pillar_fallback",
        rel_path="tools/build_dossier_prepackets.py",
        anchor=(
            "        pil = Counter(\n"
            "            pillar_by_mod[m] if pillar_by_mod.get(m) in PILLAR_TO_IDX else infer_canonical_pillar(m)\n"
            "            for m in ms\n"
            "        ).most_common(1)[0][0]"
        ),
        replacement=(
            "        pil = Counter(\n"
            '            pillar_by_mod.get(m, "foundations-algebra")\n'
            "            for m in ms\n"
            "        ).most_common(1)[0][0]"
        ),
        positive_test="tests.test_g2_slicer_and_helium_audit.TestOrderConvexSlicer.test_diamond_forbids_length_ge_2_merge_and_stays_acyclic",
        negative_test="tests.test_dossier_prepackets.TestDossierPrepackets.test_canonical_9_pillars_eliminates_foundations_algebra_fallback",
        description="Re-introduces non-canonical foundations-algebra ghost pillar fallback in tools.build_dossier_prepackets",
    ),
    # --- guards/magic_farkas_guard.py ---
    GuardMutant(
        mutant_id="magic_farkas_vertex_bound_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="        if val_dot > b_val:\n            raise MagicFarkasGuardError(",
        replacement="        if False and val_dot > b_val:\n            raise MagicFarkasGuardError(",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_farkas_spec_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_vertex_violating_bound",
        description="Disables polytope vertex upper-bound dot(y, v) <= B check in magic_farkas_guard",
    ),
    GuardMutant(
        mutant_id="magic_farkas_strict_separation_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="    if target_dot <= lhs_scaled:\n        raise MagicFarkasGuardError(",
        replacement="    if False and target_dot <= lhs_scaled:\n        raise MagicFarkasGuardError(",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_farkas_spec_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_classical_stabilizer_target_not_separated",
        description="Disables strict Farkas separation dot(y, x) > B * Dx check in magic_farkas_guard",
    ),
    GuardMutant(
        mutant_id="magic_farkas_exact_int_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="    if isinstance(val, bool) or not isinstance(val, int):\n        raise MagicFarkasGuardError(",
        replacement="    if False and (isinstance(val, bool) or not isinstance(val, int)):\n        raise MagicFarkasGuardError(",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_farkas_spec_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_float_or_bool_entries",
        description="Disables strict integer-only (no float/bool coercion) check in magic_farkas_guard",
    ),
    GuardMutant(
        mutant_id="magic_farkas_zero_axiom_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor='        if cert.get("axioms") or cert.get("quots_used") or cert.get("opaques_used"):',
        replacement='        if False and (cert.get("axioms") or cert.get("quots_used") or cert.get("opaques_used")):',
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_receipt_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_non_zero_axiom_or_smuggled_axiom",
        description="Disables zero-axiom / zero-quot / zero-opaque receipt enforcement in magic_farkas_guard",
    ),
    GuardMutant(
        mutant_id="magic_farkas_noetheron_flags_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor='        if cert.get("noetheron_flags") != 0:',
        replacement='        if False and cert.get("noetheron_flags") != 0:',
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_receipt_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_nonzero_noetheron_flags",
        description="Disables pure-CIC_0 noetheron_flags == 0 check in magic_farkas_guard",
    ),
    GuardMutant(
        mutant_id="magic_farkas_wasm_budget_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="        if not (0.0 <= k_ms < max_wasm_ms):",
        replacement="        if False and not (0.0 <= k_ms < max_wasm_ms):",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_receipt_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_wasm_latency_over_200ms",
        description="Disables < 200 ms kernel.wasm latency budget check in magic_farkas_guard",
    ),
    GuardMutant(
        mutant_id="magic_farkas_mutant_rejection_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor='        if m.get("rejected") is not True:',
        replacement='        if False and m.get("rejected") is not True:',
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_receipt_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_survived_or_insufficient_tamper_mutants",
        description="Disables fail-closed tamper mutant rejection check in magic_farkas_guard",
    ),
    GuardMutant(
        mutant_id="magic_farkas_primal_sum_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="    if w_sum != dw:\n        raise MagicFarkasGuardError(",
        replacement="    if False and w_sum != dw:\n        raise MagicFarkasGuardError(",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_primal_rom_cs_2q_exact_11_fifths_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_primal_rom_rejects_bad_sum_only",
        description="Disables affine sum(weights_num) == weights_den check in validate_primal_rom_decomposition",
    ),
    GuardMutant(
        mutant_id="magic_farkas_primal_recon_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="        if lhs != rhs:\n            raise MagicFarkasGuardError(",
        replacement="        if False and lhs != rhs:\n            raise MagicFarkasGuardError(",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_primal_rom_cs_2q_exact_11_fifths_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_primal_rom_rejects_bad_recon_only",
        description="Disables exact Pauli coordinate reconstruction check in validate_primal_rom_decomposition",
    ),
    GuardMutant(
        mutant_id="magic_farkas_strong_duality_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="    if l1_num * b_abs * dx != dw * dual_target_num:\n        raise MagicFarkasGuardError(",
        replacement="    if False and l1_num * b_abs * dx != dw * dual_target_num:\n        raise MagicFarkasGuardError(",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_primal_rom_cs_2q_exact_11_fifths_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_primal_rom_rejects_duality_gap_only",
        description="Disables primal-dual strong duality optimality check in validate_primal_rom_decomposition",
    ),
    GuardMutant(
        mutant_id="magic_farkas_proves_target_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor='        if cert.get("kernel_proves_target") is not True:',
        replacement='        if False and cert.get("kernel_proves_target") is not True:',
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_receipt_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_false_proves_target_or_changed_builtins",
        description="Disables kernel.wasm proves_target == True enforcement in validate_magic_cert_receipt",
    ),
    GuardMutant(
        mutant_id="magic_farkas_changed_builtins_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor='        if cert.get("kernel_changed_builtins"):',
        replacement='        if False and cert.get("kernel_changed_builtins"):',
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_valid_receipt_passes",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_rejects_changed_builtins_only",
        description="Disables pure-Peano empty kernel_changed_builtins enforcement in validate_magic_cert_receipt",
    ),
    GuardMutant(
        mutant_id="magic_farkas_named_state_vertices_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="    if len(vertices) != len(states) or {tuple(v) for v in vertices} != states:",
        replacement="    if False and (len(vertices) != len(states) or {tuple(v) for v in vertices} != states):",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_named_magic_states_pass",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_named_magic_state_rejects_wrong_vertices_only",
        description="Disables the check that a certificate lists every stabilizer state once in validate_named_magic_state",
    ),
    GuardMutant(
        mutant_id="magic_farkas_named_state_target_disabled",
        rel_path="guards/magic_farkas_guard.py",
        anchor="    if d != radicand or [(a * den, b * den) for a, b in pairs] != [(a * target_den, b * target_den) for a, b in num]:",
        replacement="    if False and (d != radicand or [(a * den, b * den) for a, b in pairs] != [(a * target_den, b * target_den) for a, b in num]):",
        positive_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_named_magic_states_pass",
        negative_test="tests.test_magic_polytope_cert.TestMagicFarkasGuard.test_named_magic_state_rejects_another_state_only",
        description="Disables the check that the target is the named state in validate_named_magic_state",
    ),
    # --- control/simplex_pcbm_emit.py (PP-0260) ---
    GuardMutant(
        mutant_id="simplex_pca1_mac_check_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='    if not (ok_a and ok_b):\n        raise SimplexPcbmError("Wegman-Carter F_{P61} MAC verification failed")',
        replacement='    if False and not (ok_a and ok_b):\n        raise SimplexPcbmError("Wegman-Carter F_{P61} MAC verification failed")',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_safe_simplex_pcbm_bundle_passes_full_gate",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rejects_forged_pca1_mac_bitflip",
        description="Disables dual-key Wegman-Carter F_{P61} MAC check in simplex_pcbm_emit",
    ),
    GuardMutant(
        mutant_id="simplex_pca1_canonical_tag_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='    if wc_tag_a >= P61 or wc_tag_b >= P61:\n        raise SimplexPcbmError("Non-canonical Wegman-Carter F_{P61} MAC tag (>= P61)")',
        replacement='    if False and (wc_tag_a >= P61 or wc_tag_b >= P61):\n        raise SimplexPcbmError("Non-canonical Wegman-Carter F_{P61} MAC tag (>= P61)")',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_safe_simplex_pcbm_bundle_passes_full_gate",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rejects_noncanonical_p61_mac_tag",
        description="Disables canonical < P61 MAC tag check in simplex_pcbm_emit",
    ),
    GuardMutant(
        mutant_id="simplex_pca1_ed25519_pubkey_pin_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='        if not hmac.compare_digest(pk, expected_pubkey):\n            raise SimplexPcbmError("Ed25519 pubkey does not match pinned ENGINE_ATTEST_PUBKEY")',
        replacement='        if False and not hmac.compare_digest(pk, expected_pubkey):\n            raise SimplexPcbmError("Ed25519 pubkey does not match pinned ENGINE_ATTEST_PUBKEY")',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_dual_auth_pca1_with_pinned_ed25519_passes",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rejects_unpinned_ed25519_pubkey",
        description="Disables pinned ENGINE_ATTEST_PUBKEY Ed25519 identity check in simplex_pcbm_emit",
    ),
    GuardMutant(
        mutant_id="simplex_stage0_vcg_check_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='    if not vcg["ok"]:\n        raise SimplexPcbmError(f"Stage-0 RV64IM VCG rejected .pcbm: {vcg.get(\'error\')}")',
        replacement='    if False and not vcg["ok"]:\n        raise SimplexPcbmError(f"Stage-0 RV64IM VCG rejected .pcbm: {vcg.get(\'error\')}")',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_safe_simplex_pcbm_bundle_passes_full_gate",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rejects_1bit_pcbm_text_tamper_reauthenticated_fails_vcg_or_crc",
        description="Disables Stage-0 RV64IM VCG & CRC32 check inside verify_simplex_pcbm_bundle",
    ),
    GuardMutant(
        mutant_id="simplex_ode_margin_ratchet_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor="    if claimed_eps_ode is not None and claimed_eps_ode < required_eps:",
        replacement="    if False and claimed_eps_ode is not None and claimed_eps_ode < required_eps:",
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_safe_simplex_pcbm_bundle_passes_full_gate",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rejects_weakened_zero_ode_margin",
        description="Disables Q20 Picard-Taylor ODE margin anti-weakening ratchet in simplex_pcbm_emit",
    ),
    GuardMutant(
        mutant_id="simplex_rv64im_replay_parity_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='        if (\n            sim["u_out"] != ref["u_out"]\n            or sim["u_nn"] != ref["u_nn"]\n            or sim["u_fb"] != ref["u_fb"]\n            or sim["admitted_nn"] != ref["admitted_nn"]\n        ):',
        replacement='        if False and (\n            sim["u_out"] != ref["u_out"]\n            or sim["u_nn"] != ref["u_nn"]\n            or sim["u_fb"] != ref["u_fb"]\n            or sim["admitted_nn"] != ref["admitted_nn"]\n        ):',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_safe_simplex_pcbm_bundle_passes_full_gate",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rejects_1lsb_weight_tamper_mismatch_against_spec",
        description="Disables bit-exact RV64IM replay parity check against Q4.11 Simplex spec",
    ),
    GuardMutant(
        mutant_id="simplex_closed_loop_pcc_safety_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor="        if dv_out + required_eps > -ctrl.ode_spec.rho_decay:",
        replacement="        if False and dv_out + required_eps > -ctrl.ode_spec.rho_decay:",
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rogue_neural_toploc_valid_yet_pcc_simplex_overrides_to_fallback",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rejects_unsafe_fallback_breaking_closed_loop_pcc_safety",
        description="Disables closed-loop Lyapunov PCC safety gate dv_out + eps_ode <= -rho_decay",
    ),
    GuardMutant(
        mutant_id="simplex_toploc_commitment_check_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='            if not tres["ok"]:\n                raise SimplexPcbmError(f"TOPLOC commitment failed at state {idx}: {tres[\'error\']}")',
        replacement='            if False and not tres["ok"]:\n                raise SimplexPcbmError(f"TOPLOC commitment failed at state {idx}: {tres[\'error\']}")',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_safe_simplex_pcbm_bundle_passes_full_gate",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_rejects_tampered_toploc_commitment",
        description="Disables 258-byte TOPLOC activation provenance commitment check in simplex_pcbm_emit",
    ),
    GuardMutant(
        mutant_id="simplex_compiler0_branchless_check_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='        if (w & 0x7F) in (_RV_OP_BRANCH, _RV_OP_JAL, _RV_OP_JALR):\n            raise SimplexPcbmError(f"Branch or jump forbidden by Q411PcbmCompiler0.isBranchlessProg0: 0x{w:08x}")',
        replacement='        if False and (w & 0x7F) in (_RV_OP_BRANCH, _RV_OP_JAL, _RV_OP_JALR):\n            raise SimplexPcbmError(f"Branch or jump forbidden by Q411PcbmCompiler0.isBranchlessProg0: 0x{w:08x}")',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_q411_compiler0_byte_exact_differential_lockstep_passes",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_q411_compiler0_rejects_mutants_c1_c2_c3_and_rogue_branch",
        description="Disables early Q411PcbmCompiler0.isBranchlessProg0 branch/jump rejection gate",
    ),
    GuardMutant(
        mutant_id="simplex_compiler0_ir_lockstep_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='    if lifted_ir != expected_ir:\n        raise SimplexPcbmError(\n            f"Q411PcbmCompiler0 IR lockstep mismatch: lifted {len(lifted_ir)} ops != expected {len(expected_ir)} ops"\n        )',
        replacement='    if False and lifted_ir != expected_ir:\n        raise SimplexPcbmError(\n            f"Q411PcbmCompiler0 IR lockstep mismatch: lifted {len(lifted_ir)} ops != expected {len(expected_ir)} ops"\n        )',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_q411_compiler0_byte_exact_differential_lockstep_passes",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_q411_compiler0_rejects_mutants_c1_c2_c3_and_rogue_branch",
        description="Disables lifted Rv64Op0 IR structural lockstep check against PhysProofOS.Q411PcbmCompiler0",
    ),
    GuardMutant(
        mutant_id="simplex_compiler0_byte_exact_check_disabled",
        rel_path="control/simplex_pcbm_emit.py",
        anchor='    if candidate_bytes != expected_bytes:\n        raise SimplexPcbmError("Q411PcbmCompiler0 byte-exact RV64IM encoding mismatch")',
        replacement='    if False and candidate_bytes != expected_bytes:\n        raise SimplexPcbmError("Q411PcbmCompiler0 byte-exact RV64IM encoding mismatch")',
        positive_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_q411_compiler0_byte_exact_differential_lockstep_passes",
        negative_test="tests.test_simplex_pcbm_emit.TestSimplexPcbmEmit.test_q411_compiler0_rejects_semantically_equivalent_noncanonical_encoding",
        description="Disables byte-exact RV64IM machine-word lockstep check against PhysProofOS.Q411PcbmCompiler0",
    ),
    # --- campaigns/ym_lattice_gribov_campaign.py (DR-20261223-49DF) ---
    GuardMutant(
        mutant_id="ym_campaign_fp64_sku_ban_disabled",
        rel_path="campaigns/ym_lattice_gribov_campaign.py",
        anchor='    if not jax_enable_x64:\n        raise YMCampaignGuardError("FP64 required: JAX_ENABLE_X64 must be enabled for lattice MC & Gribov.")',
        replacement='    if False and not jax_enable_x64:\n        raise YMCampaignGuardError("FP64 required: JAX_ENABLE_X64 must be enabled for lattice MC & Gribov.")',
        positive_test="tests.test_ym_cic0_campaign.TestYMCic0AndCampaign.test_valid_guards_pass",
        negative_test="tests.test_ym_cic0_campaign.TestYMCic0AndCampaign.test_banned_fp64_sku_rejected",
        description="Disables FP64 JAX_ENABLE_X64 guard in ym_lattice_gribov_campaign",
    ),
    GuardMutant(
        mutant_id="ym_campaign_cu_cap_disabled",
        rel_path="campaigns/ym_lattice_gribov_campaign.py",
        anchor='    if est > cap:\n        raise YMCampaignGuardError(f"Estimated CU {est:.2f} exceeds hard expedition cap {cap:.2f} CU.")',
        replacement='    if False and est > cap:\n        raise YMCampaignGuardError(f"Estimated CU {est:.2f} exceeds hard expedition cap {cap:.2f} CU.")',
        positive_test="tests.test_ym_cic0_campaign.TestYMCic0AndCampaign.test_valid_guards_pass",
        negative_test="tests.test_ym_cic0_campaign.TestYMCic0AndCampaign.test_cu_budget_cap_rejected",
        description="Disables 8.0 CU hard expedition cap in ym_lattice_gribov_campaign",
    ),
    GuardMutant(
        mutant_id="ym_campaign_sibling_teardown_guard_disabled",
        rel_path="campaigns/ym_lattice_gribov_campaign.py",
        anchor='    if name in PROTECTED_SIBLING_SESSIONS or name != owned_session:',
        replacement='    if False and (name in PROTECTED_SIBLING_SESSIONS or name != owned_session):',
        positive_test="tests.test_ym_cic0_campaign.TestYMCic0AndCampaign.test_valid_guards_pass",
        negative_test="tests.test_ym_cic0_campaign.TestYMCic0AndCampaign.test_sibling_teardown_rejected",
        description="Disables sibling-session teardown protection in ym_lattice_gribov_campaign",
    ),
    # --- guards/landauer_erasure_guard.py ---
    GuardMutant(
        mutant_id="landauer_erasure_exact_int_disabled",
        rel_path="guards/landauer_erasure_guard.py",
        anchor="    if isinstance(val, bool) or not isinstance(val, int):\n        raise LandauerErasureGuardError(",
        replacement="    if False and (isinstance(val, bool) or not isinstance(val, int)):\n        raise LandauerErasureGuardError(",
        positive_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_valid_landauer_spec_passes",
        negative_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_rejects_float_or_bool_or_negative_entries",
        description="Disables exact integer-only (no float/bool coercion) check in landauer_erasure_guard",
    ),
    GuardMutant(
        mutant_id="landauer_erasure_fiber_collision_disabled",
        rel_path="guards/landauer_erasure_guard.py",
        anchor="    if fiber_size < 2:\n        raise LandauerErasureGuardError(",
        replacement="    if False and fiber_size < 2:\n        raise LandauerErasureGuardError(",
        positive_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_valid_landauer_spec_passes",
        negative_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_rejects_reversible_gate_without_collision",
        description="Disables irreversible collision fiber_size >= 2 check in landauer_erasure_guard",
    ),
    GuardMutant(
        mutant_id="landauer_erasure_bath_deficit_disabled",
        rel_path="guards/landauer_erasure_guard.py",
        anchor="    if b_out >= required_bath_out:\n        raise LandauerErasureGuardError(",
        replacement="    if False and b_out >= required_bath_out:\n        raise LandauerErasureGuardError(",
        positive_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_valid_landauer_spec_passes",
        negative_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_rejects_sufficient_bath_capacity",
        description="Disables Landauer bath-deficit check b_out < fiber_size * bath_in in landauer_erasure_guard",
    ),
    GuardMutant(
        mutant_id="landauer_erasure_zero_axiom_disabled",
        rel_path="guards/landauer_erasure_guard.py",
        anchor='        if cert.get("axioms") or cert.get("quots_used") or cert.get("opaques_used"):',
        replacement='        if False and (cert.get("axioms") or cert.get("quots_used") or cert.get("opaques_used")):',
        positive_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_valid_receipt_passes",
        negative_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_rejects_non_zero_axiom_or_smuggled_axiom",
        description="Disables zero-axiom / zero-quot / zero-opaque enforcement in landauer_erasure_guard",
    ),
    GuardMutant(
        mutant_id="landauer_erasure_changed_builtins_disabled",
        rel_path="guards/landauer_erasure_guard.py",
        anchor='        if cert.get("kernel_changed_builtins"):',
        replacement='        if False and cert.get("kernel_changed_builtins"):',
        positive_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_valid_receipt_passes",
        negative_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_rejects_changed_builtins_or_unproved_target",
        description="Disables pure-Peano empty kernel_changed_builtins enforcement in landauer_erasure_guard",
    ),
    GuardMutant(
        mutant_id="landauer_erasure_noetheron_flags_disabled",
        rel_path="guards/landauer_erasure_guard.py",
        anchor='        if cert.get("noetheron_flags") != 0:',
        replacement='        if False and cert.get("noetheron_flags") != 0:',
        positive_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_valid_receipt_passes",
        negative_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_rejects_nonzero_noetheron_flags",
        description="Disables pure-CIC_0 noetheron_flags == 0 check in landauer_erasure_guard",
    ),
    GuardMutant(
        mutant_id="landauer_erasure_wasm_budget_disabled",
        rel_path="guards/landauer_erasure_guard.py",
        anchor="        if not (0.0 <= k_ms < max_wasm_ms):",
        replacement="        if False and not (0.0 <= k_ms < max_wasm_ms):",
        positive_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_valid_receipt_passes",
        negative_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_rejects_wasm_latency_over_200ms",
        description="Disables < 200 ms kernel.wasm latency budget check in landauer_erasure_guard",
    ),
    GuardMutant(
        mutant_id="landauer_erasure_mutant_rejection_disabled",
        rel_path="guards/landauer_erasure_guard.py",
        anchor='        if m.get("rejected") is not True:',
        replacement='        if False and m.get("rejected") is not True:',
        positive_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_valid_receipt_passes",
        negative_test="tests.test_landauer_erasure_cert.TestLandauerErasureGuard.test_rejects_survived_or_insufficient_tamper_mutants",
        description="Disables fail-closed tamper mutant rejection check in landauer_erasure_guard",
    ),
    # --- campaigns/conjecture_falsifier.py ---
    GuardMutant(
        mutant_id="falsifier_class_a_axiom_gate_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor='    if cert_receipt.get("axioms") or cert_receipt.get("quots_used") or cert_receipt.get("opaques_used"):',
        replacement='    if False and (cert_receipt.get("axioms") or cert_receipt.get("quots_used") or cert_receipt.get("opaques_used")):',
        positive_test="tests.test_conjecture_falsifier.TestConjectureFalsifierGuards.test_class_a_promotion_accepts_clean_zero_axiom_receipt",
        negative_test="tests.test_conjecture_falsifier.TestConjectureFalsifierGuards.test_class_a_promotion_rejects_axioms_quots_opaques_and_class_c",
        description="Disables zero-axiom/zero-quot/zero-opaque gate in campaigns.conjecture_falsifier.assert_class_a_promotion_eligible",
    ),
    GuardMutant(
        mutant_id="falsifier_i3322_projector_idempotence_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor='            if mm != dm:\n                raise FalsifierError(f"Projector {label}{idx} is not idempotent (P^2 != P)")',
        replacement='            if False and mm != dm:\n                raise FalsifierError(f"Projector {label}{idx} is not idempotent (P^2 != P)")',
        positive_test="tests.test_conjecture_falsifier.TestConjectureFalsifierGuards.test_exact_witness_validators_accept_valid_counterexamples",
        negative_test="tests.test_conjecture_falsifier.TestConjectureFalsifierGuards.test_i3322_validator_rejects_non_idempotent_projector",
        description="Disables exact projector idempotence (P^2 = P) gate in campaigns.conjecture_falsifier.validate_i3322_witness",
    ),
    GuardMutant(
        mutant_id="falsifier_u2_fp64_sku_ban_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor="        if requires_fp64 and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:",
        replacement="        if False and requires_fp64 and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:",
        positive_test="tests.test_conjecture_falsifier.TestConjectureFalsifierGuards.test_colab_u2_plan_accepts_valid_a100_run",
        negative_test="tests.test_conjecture_falsifier.TestConjectureFalsifierGuards.test_colab_u2_plan_rejects_fp64_banned_skus_and_cap_breaches",
        description="Disables FP64 GPU SKU allowlist (a100/h100 only) in campaigns.conjecture_falsifier.validate_falsifier_colab_plan",
    ),
    GuardMutant(
        mutant_id="falsifier_lean_zero_axiom_gate_disabled",
        rel_path="forge/falsifier_lean_check.py",
        anchor="    if not isinstance(axioms, list) or axioms != []:",
        replacement="    if False and (not isinstance(axioms, list) or axioms != []):",
        positive_test="tests.test_falsifier_lean_check.TestFalsifierLeanCheckGuards.test_lean_verdict_guard_accepts_clean_v437_verdict",
        negative_test="tests.test_falsifier_lean_check.TestFalsifierLeanCheckGuards.test_lean_verdict_guard_rejects_axioms_sorry_wrong_version_and_bool_u",
        description="Disables empty-env 0-axiom gate in forge.falsifier_lean_check.assert_lean_v437_verdict_clean",
    ),
    GuardMutant(
        mutant_id="falsifier_lean_bool_u_gate_disabled",
        rel_path="forge/falsifier_lean_check.py",
        anchor="    if isinstance(bool_u, bool) or bool_u not in (0, None):",
        replacement="    if False and (isinstance(bool_u, bool) or bool_u not in (0, None)):",
        positive_test="tests.test_falsifier_lean_check.TestFalsifierLeanCheckGuards.test_lean_verdict_guard_accepts_clean_v437_verdict",
        negative_test="tests.test_falsifier_lean_check.TestFalsifierLeanCheckGuards.test_lean_verdict_guard_rejects_axioms_sorry_wrong_version_and_bool_u",
        description="Disables lean4#17202 bool_universe_parameters gate in forge.falsifier_lean_check.assert_lean_v437_verdict_clean",
    ),
    GuardMutant(
        mutant_id="falsifier_wh_zero_state_gate_disabled",
        rel_path="forge/werner_holevo_cic0.py",
        anchor="    if norm_sq <= 0:",
        replacement="    if False and norm_sq <= 0:",
        positive_test="tests.test_werner_holevo_cic0.TestWernerHolevoGuards.test_validator_accepts_entangled_bell_breach_and_snaps_gpu",
        negative_test="tests.test_werner_holevo_cic0.TestWernerHolevoGuards.test_validator_rejects_product_state_and_p2_multiplicative",
        description="Disables non-zero quantum state norm guard in forge.werner_holevo_cic0.validate_werner_holevo_witness",
    ),
    GuardMutant(
        mutant_id="falsifier_wh_nonzero_natval_gate_disabled",
        rel_path="forge/werner_holevo_cic0.py",
        anchor="    if nonzero_nat_lits:",
        replacement="    if False and nonzero_nat_lits:",
        positive_test="tests.test_werner_holevo_cic0.TestWernerHolevoGuards.test_zero_nat_shortcut_guard_accepts_binary_closure",
        negative_test="tests.test_werner_holevo_cic0.TestWernerHolevoGuards.test_zero_nat_shortcut_guard_rejects_nat_shortcuts_and_literals",
        description="Disables non-zero natVal literal ban in forge.werner_holevo_cic0.assert_zero_nat_shortcuts",
    ),
    GuardMutant(
        mutant_id="falsifier_wh_zero_nat_shortcut_gate_disabled",
        rel_path="forge/werner_holevo_cic0.py",
        anchor="    if audit.law_checked:",
        replacement="    if False and audit.law_checked:",
        positive_test="tests.test_werner_holevo_cic0.TestWernerHolevoGuards.test_zero_nat_shortcut_guard_accepts_binary_closure",
        negative_test="tests.test_werner_holevo_cic0.TestWernerHolevoGuards.test_zero_nat_shortcut_guard_rejects_nat_shortcuts_and_literals",
        description="Disables zero-native-Nat-shortcut gate in forge.werner_holevo_cic0.assert_zero_nat_shortcuts",
    ),
    GuardMutant(
        mutant_id="falsifier_sim_hook_status_gate_disabled",
        rel_path="forge/falsifier_sim_hook.py",
        anchor="        if status != STATUS_FALSIFIED_CLASS_A:",
        replacement="        if False and status != STATUS_FALSIFIED_CLASS_A:",
        positive_test="tests.test_falsifier_sim_hook.TestFalsifierSimHookGuards.test_gate_accepts_class_a_falsification_and_records_in_sim",
        negative_test="tests.test_falsifier_sim_hook.TestFalsifierSimHookGuards.test_gate_rejects_class_c_suppression_and_heldout_or_tcb_leaks",
        description="Disables Class-A falsification status gate in forge.falsifier_sim_hook.assert_falsify_before_prove_gate",
    ),
    GuardMutant(
        mutant_id="falsifier_sim_hook_class_a_gate_disabled",
        rel_path="forge/falsifier_sim_hook.py",
        anchor="            assert_class_a_promotion_eligible(cert)",
        replacement="            pass",
        positive_test="tests.test_falsifier_sim_hook.TestFalsifierSimHookGuards.test_gate_accepts_class_a_falsification_and_records_in_sim",
        negative_test="tests.test_falsifier_sim_hook.TestFalsifierSimHookGuards.test_gate_rejects_class_c_suppression_and_heldout_or_tcb_leaks",
        description="Disables Class-A certificate verification gate in forge.falsifier_sim_hook.assert_falsify_before_prove_gate",
    ),
    # --- paid machines and balances ---
    GuardMutant(
        mutant_id="paid_session_unconfirmed_stop_accepted",
        rel_path="campaigns/paid_session.py",
        anchor="        return StopOutcome(False, detail)\n\n    def stop_or_raise",
        replacement="        return StopOutcome(True, detail)\n\n    def stop_or_raise",
        positive_test="tests.test_paid_machine_safety.TestPaidSession.test_normal_run_stops_the_machine",
        negative_test="tests.test_paid_machine_safety.TestPaidSession.test_failed_stop_or_unreadable_listing_is_never_confirmed",
        description="Counts a machine as stopped although every stop command failed",
    ),
    GuardMutant(
        mutant_id="paid_session_unnamed_machine_ignored",
        rel_path="campaigns/paid_session.py",
        anchor="            if strangers:",
        replacement="            if False:",
        positive_test="tests.test_paid_machine_safety.TestPaidSession.test_unnamed_machine_that_ran_before_is_not_blamed_on_this_start",
        negative_test="tests.test_paid_machine_safety.TestPaidSession.test_machine_left_by_a_killed_start_is_reported_and_not_stopped",
        description="Hides a machine without a name that an interrupted start left",
    ),
    GuardMutant(
        mutant_id="paid_session_unreadable_listing_accepted",
        rel_path="campaigns/paid_session.py",
        anchor="        if found is None:\n            raise NotSafeToStartError(",
        replacement="        if False:\n            raise NotSafeToStartError(",
        positive_test="tests.test_paid_machine_safety.TestPaidSession.test_normal_run_stops_the_machine",
        negative_test="tests.test_paid_machine_safety.TestPaidSession.test_start_is_refused_when_listing_fails_or_name_already_runs",
        description="Starts a paid machine although the running ones cannot be listed",
    ),
    GuardMutant(
        mutant_id="fleet_arbiter_unknown_balance_accepted",
        rel_path="campaigns/fleet_arbiter.py",
        anchor="    if slot not in readable:\n        violations.append(f\"balance_unknown:{slot}\")",
        replacement="    if slot not in readable:\n        pass",
        positive_test="tests.test_paid_machine_safety.TestBalancesAndFleetLedger.test_floor_lets_a_slot_with_enough_balance_start",
        negative_test="tests.test_paid_machine_safety.TestBalancesAndFleetLedger.test_floor_refuses_an_unknown_or_low_balance",
        description="Accepts a slot whose balance cannot be read",
    ),
    GuardMutant(
        mutant_id="purity_unstopped_machine_exit_code_ignored",
        rel_path="campaigns/purity_graduation_worker.py",
        anchor="    if colab and not colab[\"colab_stopped\"]:",
        replacement="    if False:",
        positive_test="tests.test_paid_machine_safety.TestPurityJob.test_normal_run",
        negative_test="tests.test_paid_machine_safety.TestPurityJob.test_failed_stop_is_not_a_success_and_keeps_the_records",
        description="Lets the nightly job end with success although its machine may still run",
    ),
    GuardMutant(
        mutant_id="billing_killswitch_inactive_function_accepted",
        rel_path="tools/provision_gcp_billing_killswitch.py",
        anchor="        \"ok\": dry[\"ok\"],",
        replacement="        \"ok\": True,",
        positive_test="tests.test_paid_machine_safety.TestBillingKillSwitch.test_second_run_changes_nothing",
        negative_test="tests.test_paid_machine_safety.TestBillingKillSwitch.test_function_that_is_not_active_is_not_a_success",
        description="Reports the $1 cap as installed although its function is not active",
    ),
    GuardMutant(
        mutant_id="purity_existing_folder_guard_disabled",
        rel_path="campaigns/purity_graduation_worker.py",
        anchor="        if worktree_dir.exists() and (not",
        replacement="        if False and (not",
        positive_test="tests.test_purity_graduation_worker.TestPurityGraduationWorker.test_safety_guards_worktree_session_cu_and_scrub",
        negative_test="tests.test_purity_graduation_worker.TestPurityGraduationWorker.test_folder_with_files_is_refused_and_left_alone",
        description="Uses a folder that already holds files as a worktree",
    ),
    GuardMutant(
        mutant_id="weakbsd_axiom_audit_disabled",
        rel_path="campaigns/weakbsd_replay_runner.py",
        anchor="                if final_rc == 0 and not uses_only_standard_axioms(",
        replacement="                if False and not uses_only_standard_axioms(",
        positive_test="tests.test_paid_machine_safety.TestWeakBSDReplay.test_normal_resume_stops_the_machine",
        negative_test="tests.test_paid_machine_safety.TestWeakBSDReplay.test_replay_that_rests_on_other_axioms_has_not_passed",
        description="Passes a weak-BSD replay whose theorem rests on other axioms",
    ),
    GuardMutant(
        mutant_id="c3b_foreign_signal_guard_disabled",
        rel_path="campaigns/c3b_hepdata_pyhf.py",
        anchor="    if len(signal_names) != 1:",
        replacement="    if False:",
        positive_test="tests.test_wave2_campaigns.TestC3aAndC3bCollider.test_c3b_g1_human_gate_and_cls_exclusion",
        negative_test="tests.test_wave2_campaigns.TestC3aAndC3bCollider.test_c3b_uses_only_the_signal_of_the_requested_model",
        description="Computes a limit without exactly one signal sample of the requested model",
    ),
    GuardMutant(
        mutant_id="sbi18d_missing_cross_check_accepted",
        rel_path="wave2/sbi_flow_boed_18d.py",
        anchor="        if smelli_audit.get(key) is None:",
        replacement="        if False:",
        positive_test="tests.test_sbi_flow_boed_18d.TestSbiFlowBoed18D.test_smoke_18d_calibration_fp64_and_oed_lock_pass",
        negative_test="tests.test_sbi_flow_boed_18d.TestSbiFlowBoed18D.test_physics_cross_check_that_did_not_run_is_refused",
        description="Accepts an 18-parameter report whose smelli or CLASS check did not run",
    ),
    # --- guards/qca_liv_calibration.py (CNL-20261227-2F80) ---
    GuardMutant(
        mutant_id="qca_liv_eqg2_stale_baseline_check_disabled",
        rel_path="guards/qca_liv_calibration.py",
        anchor="    elif float(eqg2) < LHAASO_EQG2_SUBLUMINAL_GEV:",
        replacement="    elif False and float(eqg2) < LHAASO_EQG2_SUBLUMINAL_GEV:",
        positive_test="tests.test_qca_liv_calibration.TestQcaLivCalibration.test_valid_lhaaso_2024_and_bcc_grid_convergence",
        negative_test="tests.test_qca_liv_calibration.TestQcaLivCalibration.test_rejects_stale_fermi_quadratic_baseline_and_existential_overclaim",
        description="Disables LHAASO 2024 E_QG,2 >= 6.9e11 GeV guard allowing stale 1.3e11 GeV Fermi-LAT substitution",
    ),
    # --- forge/engine_loop.py ---
    GuardMutant(
        mutant_id="engine_loop_autonomous_rsi_default_guard_disabled",
        rel_path="forge/engine_loop.py",
        anchor="    if autonomous_rsi_enabled and not operator_authorized:",
        replacement="    if False and autonomous_rsi_enabled and not operator_authorized:",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_autonomous_rsi_disabled_by_default",
        description="Disables AUTONOMOUS_RSI_DEFAULT_ENABLED == False fail-closed guard in forge.engine_loop",
    ),
    GuardMutant(
        mutant_id="engine_loop_claude_allowlist_wildcard_disabled",
        rel_path="forge/engine_loop.py",
        anchor="        if _CLAUDE_FRONTIER_RE.match(norm):",
        replacement="        if True:",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_banned_models_and_sub_neon_rejected",
        description="Bypasses Claude frontier Opus/Sonnet regex allowlist in forge.engine_loop",
    ),
    GuardMutant(
        mutant_id="engine_loop_nanoda_proves_target_disabled",
        rel_path="forge/engine_loop.py",
        anchor='        if nanoda.get("proves_target") is not True:',
        replacement='        if False and nanoda.get("proves_target") is not True:',
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_three_kernel_gate_rejects_proves_target_false_and_nonempty_builtins",
        description="Disables nanoda_lib proves_target == True promotion gate in forge.engine_loop",
    ),
    GuardMutant(
        mutant_id="engine_loop_nanoda_ok_check_disabled",
        rel_path="forge/engine_loop.py",
        anchor='        if nanoda.get("ok") is not True:',
        replacement='        if False and nanoda.get("ok") is not True:',
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_three_kernel_gate_rejects_proves_target_false_and_nonempty_builtins",
        description="Disables nanoda_lib ok == True check in forge.engine_loop 3-kernel promotion gate",
    ),
    GuardMutant(
        mutant_id="engine_loop_stock_axioms_missing_disabled",
        rel_path="forge/engine_loop.py",
        anchor="    if not isinstance(raw_axioms, (list, tuple)) or not all(isinstance(a, str) and a.strip() for a in raw_axioms):",
        replacement="    if False and (not isinstance(raw_axioms, (list, tuple)) or not all(isinstance(a, str) and a.strip() for a in raw_axioms)):",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_three_kernel_gate_rejects_proves_target_false_and_nonempty_builtins",
        description="Allows missing or malformed stock_eval['axioms'] to masquerade as 0 axioms in forge.engine_loop",
    ),
    GuardMutant(
        mutant_id="engine_loop_unsupported_tier_disabled",
        rel_path="forge/engine_loop.py",
        anchor='    if target.tier not in ("zero_axiom", "standard"):',
        replacement='    if False and target.tier not in ("zero_axiom", "standard"):',
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_three_kernel_gate_rejects_proves_target_false_and_nonempty_builtins",
        description="Disables explicit target.tier allowlist guard in forge.engine_loop promotion gate",
    ),
    GuardMutant(
        mutant_id="engine_loop_nanoda_changed_builtins_disabled",
        rel_path="forge/engine_loop.py",
        anchor="        if not isinstance(changed_b, (list, tuple)) or len(changed_b) != 0:",
        replacement="        if False and (not isinstance(changed_b, (list, tuple)) or len(changed_b) != 0):",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_three_kernel_gate_rejects_proves_target_false_and_nonempty_builtins",
        description="Disables empty list/tuple changed_builtins check in forge.engine_loop 3-kernel promotion gate",
    ),
    GuardMutant(
        mutant_id="engine_loop_blind_audit_self_collusion_disabled",
        rel_path="forge/engine_loop.py",
        anchor="        elif claimant_norm and rev_norm == claimant_norm:",
        replacement="        elif False and claimant_norm and rev_norm == claimant_norm:",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_three_kernel_gate_rejects_blind_audit_collusion_and_noetheron_flags",
        description="Disables route-around-claimant anti-collusion check in forge.engine_loop blind 3-mode audit gate",
    ),
    GuardMutant(
        mutant_id="engine_loop_noetheron_flags_check_disabled",
        rel_path="forge/engine_loop.py",
        anchor="            or noeth_flags != 0",
        replacement="            or False",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_three_kernel_gate_rejects_blind_audit_collusion_and_noetheron_flags",
        description="Disables noetheron.wasm flags == 0 check in forge.engine_loop 3-kernel promotion gate",
    ),
    GuardMutant(
        mutant_id="engine_loop_saturation_p8_stop_disabled",
        rel_path="forge/engine_loop.py",
        anchor="        if sat_dec.saturated:",
        replacement="        if False and sat_dec.saturated:",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_closed_loop_promotion_all_three_kernels",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_patience3_saturation_honest_p8_stop",
        description="Disables patience=3 honest P8 saturation early stop in forge.engine_loop",
    ),
    GuardMutant(
        mutant_id="engine_loop_attempt_prompt_sha_mismatch_disabled",
        rel_path="forge/engine_loop.py",
        anchor="    if prompt_sha256 != expected_prompt_sha:",
        replacement="    if False and prompt_sha256 != expected_prompt_sha:",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_attempt_receipt_logging_jsonl_roundtrip_in_episode",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_attempt_receipt_validation_fail_closed",
        description="Disables prompt_sha256 integrity verification in forge.engine_loop.validate_attempt_receipt",
    ),
    GuardMutant(
        mutant_id="engine_loop_attempt_missing_seed_disabled",
        rel_path="forge/engine_loop.py",
        anchor="    if not seed_valid:",
        replacement="    if False and not seed_valid:",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_attempt_receipt_logging_jsonl_roundtrip_in_episode",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_attempt_receipt_validation_fail_closed",
        description="Disables mandatory explicit seed verification in forge.engine_loop.validate_attempt_receipt",
    ),
    GuardMutant(
        mutant_id="engine_loop_attempt_token_sum_mismatch_disabled",
        rel_path="forge/engine_loop.py",
        anchor="    if tt != pt + ct:",
        replacement="    if False and tt != pt + ct:",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_attempt_receipt_logging_jsonl_roundtrip_in_episode",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_attempt_receipt_validation_fail_closed",
        description="Disables total_tokens == prompt_tokens + completion_tokens check in forge.engine_loop.validate_attempt_receipt",
    ),
    GuardMutant(
        mutant_id="engine_loop_attempt_missing_failure_reason_disabled",
        rel_path="forge/engine_loop.py",
        anchor="        if not failure_reason.strip():",
        replacement="        if False and not failure_reason.strip():",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_attempt_receipt_logging_jsonl_roundtrip_in_episode",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_attempt_receipt_validation_fail_closed",
        description="Disables mandatory failure_reason check on failed attempts in forge.engine_loop.validate_attempt_receipt",
    ),
    GuardMutant(
        mutant_id="engine_loop_attempt_promoted_gate_consistency_disabled",
        rel_path="forge/engine_loop.py",
        anchor="        if bad_prom_gates:",
        replacement="        if False and bad_prom_gates:",
        positive_test="tests.test_engine_loop.TestEngineLoop.test_positive_attempt_receipt_logging_jsonl_roundtrip_in_episode",
        negative_test="tests.test_engine_loop.TestEngineLoop.test_negative_attempt_receipt_validation_fail_closed",
        description="Disables promoted-attempt all-promotion-gates-pass invariant in forge.engine_loop.validate_attempt_receipt",
    ),
    # --- forge/engine_runner.py (pre-registered head-to-head fairness & paired McNemar guards) ---
    GuardMutant(
        mutant_id="engine_runner_h2h_heldout_overlap_disabled",
        rel_path="forge/engine_runner.py",
        anchor='    if overlap:\n        raise HeldOutLeakageError(\n            f"Unseen head-to-head targets overlap ForgeSIM evolve set: {overlap}"\n        )',
        replacement='    if False and overlap:\n        raise HeldOutLeakageError(\n            f"Unseen head-to-head targets overlap ForgeSIM evolve set: {overlap}"\n        )',
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables ForgeSIM X_evolve overlap HeldOutLeakageError firewall in forge.engine_runner.create_head_to_head_protocol",
    ),
    GuardMutant(
        mutant_id="engine_runner_h2h_protocol_sha_mismatch_disabled",
        rel_path="forge/engine_runner.py",
        anchor='    if protocol.get("protocol_sha256") != expected_sha:',
        replacement='    if False and protocol.get("protocol_sha256") != expected_sha:',
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables pre-registered protocol_sha256 tamper check in forge.engine_runner.validate_head_to_head_protocol",
    ),
    GuardMutant(
        mutant_id="engine_runner_h2h_model_mismatch_disabled",
        rel_path="forge/engine_runner.py",
        anchor='        if str(rec["model_canonical_id"]) != expected_model:',
        replacement='        if False and str(rec["model_canonical_id"]) != expected_model:',
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables identical canonical model enforcement across arms in forge.engine_runner",
    ),
    GuardMutant(
        mutant_id="engine_runner_h2h_budget_exceeded_disabled",
        rel_path="forge/engine_runner.py",
        anchor="    if total_tokens > total_budget:",
        replacement="    if False and total_tokens > total_budget:",
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables pre-registered total_token_budget cap enforcement in forge.engine_runner",
    ),
    GuardMutant(
        mutant_id="engine_runner_h2h_mcnemar_negative_discordant_disabled",
        rel_path="forge/engine_runner.py",
        anchor="    if (\n        isinstance(b_engine_loop_only, bool)",
        replacement="    if False and (\n        isinstance(b_engine_loop_only, bool)",
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables non-negative integer discordant-pair validation in forge.engine_runner.exact_mcnemar_two_sided",
    ),
    GuardMutant(
        mutant_id="engine_runner_h2h_prompt_fairness_substrings_disabled",
        rel_path="forge/engine_runner.py",
        anchor="            if forb in prompt_text:",
        replacement="            if False and forb in prompt_text:",
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables forbidden prompt substring check in forge.engine_runner._validate_arm_attempts",
    ),
    GuardMutant(
        mutant_id="engine_runner_h2h_shared_r1_task_block_disabled",
        rel_path="forge/engine_runner.py",
        anchor="            if not sp or not lp or sp not in lp:",
        replacement="            if False and (not sp or not lp or sp not in lp):",
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables identical shared Round-1 task-block check between arms in forge.engine_runner.evaluate_head_to_head_comparison",
    ),
    GuardMutant(
        mutant_id="engine_runner_h2h_compiler_only_exact_match_disabled",
        rel_path="forge/engine_runner.py",
        anchor='                if str(curr_rec["prompt_text"]) != expected_repair_prompt:',
        replacement='                if False and str(curr_rec["prompt_text"]) != expected_repair_prompt:',
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables exact full-string verbatim compiler-only repair prompt equality check in forge.engine_runner._validate_arm_attempts",
    ),
    GuardMutant(
        mutant_id="engine_runner_h2h_contiguous_round_idx_disabled",
        rel_path="forge/engine_runner.py",
        anchor='            if int(rec["round_idx"]) != expected_r:',
        replacement='            if False and int(rec["round_idx"]) != expected_r:',
        positive_test="tests.test_engine_runner.TestEngineRunner.test_positive_head_to_head_protocol_and_honest_comparison",
        negative_test="tests.test_engine_runner.TestEngineRunner.test_negative_head_to_head_fairness_guards_fail_closed",
        description="Disables contiguous 1..k round_idx enforcement per target in forge.engine_runner._validate_arm_attempts",
    ),
    # --- campaigns/crsi_sim_bakeoff.py (strict X_evolve-only distillation firewall) ---
    GuardMutant(
        mutant_id="bakeoff_strict_evolve_only_rule_firewall_disabled",
        rel_path="campaigns/crsi_sim_bakeoff.py",
        anchor="    if leaked_rules:\n        raise HeldOutLeakageError(",
        replacement="    if False and leaked_rules:\n        raise HeldOutLeakageError(",
        positive_test="tests.test_crsi_sim_bakeoff.TestCrsiSimBakeoff.test_strict_evolve_only_distillation_and_honest_ood_transfer",
        negative_test="tests.test_crsi_sim_bakeoff.TestCrsiSimBakeoff.test_negative_heldout_only_rule_leakage_raises_heldout_leakage_error",
        description="Disables strict X_evolve-only rule distillation HeldOutLeakageError firewall in campaigns.crsi_sim_bakeoff",
    ),
    GuardMutant(
        mutant_id="bakeoff_ood_transfer_strict_enforce_disabled",
        rel_path="campaigns/crsi_sim_bakeoff.py",
        anchor="    if strict_enforce and leaked_witness_rules:",
        replacement="    if False and strict_enforce and leaked_witness_rules:",
        positive_test="tests.test_crsi_sim_bakeoff.TestCrsiSimBakeoff.test_strict_evolve_only_distillation_and_honest_ood_transfer",
        negative_test="tests.test_crsi_sim_bakeoff.TestCrsiSimBakeoff.test_negative_heldout_only_rule_leakage_raises_heldout_leakage_error",
        description="Disables strict_enforce OOD witness leakage check in campaigns.crsi_sim_bakeoff.measure_ood_transfer_delta",
    ),
    GuardMutant(
        mutant_id="bakeoff_strict_evolve_only_r3_heldout_check_disabled",
        rel_path="campaigns/crsi_sim_bakeoff.py",
        anchor='        allowed_evolve_r3 = distill_evolve_only_rule_ids(split, "round3_sim_full")\n        assert_strict_evolve_only_rules(',
        replacement='        allowed_evolve_r3 = distill_evolve_only_rule_ids(split, "round3_sim_full")\n        if False: assert_strict_evolve_only_rules(',
        positive_test="tests.test_crsi_sim_bakeoff.TestCrsiSimBakeoff.test_strict_evolve_only_distillation_and_honest_ood_transfer",
        negative_test="tests.test_crsi_sim_bakeoff.TestCrsiSimBakeoff.test_negative_heldout_only_rule_leakage_raises_heldout_leakage_error",
        description="Disables strict_evolve_only held-out witness leakage check on round3_sim_full in build_bakeoff_sim_and_receipt",
    ),
    # --- campaigns/physproof_bench_arena.py (live per-contestant false-green probe guard) ---
    GuardMutant(
        mutant_id="bench_false_green_unmeasured_zero_rejected_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor='    if status != "live_measured" or total <= 0 or not isinstance(probe_results, list) or len(probe_results) != total:',
        replacement='    if False and (status != "live_measured" or total <= 0 or not isinstance(probe_results, list) or len(probe_results) != total):',
        positive_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_live_measured_per_contestant_false_green_catch_rate",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_negative_fabricated_or_inconsistent_false_green_metrics_rejected",
        description="Allows unmeasured or hardcoded 0 false-green contestant summaries in campaigns.physproof_bench_arena",
    ),
    GuardMutant(
        mutant_id="bench_false_green_count_conservation_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor="    if caught < 0 or leaked < 0 or (caught + leaked) != total:",
        replacement="    if False and (caught < 0 or leaked < 0 or (caught + leaked) != total):",
        positive_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_live_measured_per_contestant_false_green_catch_rate",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_negative_fabricated_or_inconsistent_false_green_metrics_rejected",
        description="Disables caught + leaked == total conservation check for per-contestant false-green probes",
    ),
    GuardMutant(
        mutant_id="bench_false_green_catch_rate_forged_disabled",
        rel_path="campaigns/physproof_bench_arena.py",
        anchor="        or abs(float(raw_catch_rate) - expected_catch_rate) > 1e-4",
        replacement="        or False",
        positive_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_positive_live_measured_per_contestant_false_green_catch_rate",
        negative_test="tests.test_physproof_bench_arena.TestPhysProofBenchArena.test_negative_fabricated_or_inconsistent_false_green_metrics_rejected",
        description="Allows forged false_green_catch_rate mismatching caught/total in assert_false_green_metrics_measured",
    ),
    # --- campaigns/pple_fixtures.py (Epoch-4 chaining & Class A/C provenance guards) ---
    GuardMutant(
        mutant_id="pple_epoch4_class_a_proves_target_disabled",
        rel_path="campaigns/pple_fixtures.py",
        anchor="    if item.nanoda_proves_target is not True:",
        replacement="    if False and item.nanoda_proves_target is not True:",
        positive_test="tests.test_omnibus_and_pple.TestPpleV1Fixtures.test_epoch4_chaining_class_a_and_class_c_and_edge_wasm",
        negative_test="tests.test_omnibus_and_pple.TestPpleV1Fixtures.test_negative_epoch4_unverified_class_a_and_bad_class_c_and_wrong_base_rejected",
        description="Allows unproved Class A closure (nanoda_proves_target=False) into Epoch-4 PPLE v1 bundle",
    ),
    GuardMutant(
        mutant_id="pple_epoch4_class_c_trust_tier_disabled",
        rel_path="campaigns/pple_fixtures.py",
        anchor="    if item.trust_tier != REQUIRED_CLASS_C_TRUST_TIER:",
        replacement="    if False and item.trust_tier != REQUIRED_CLASS_C_TRUST_TIER:",
        positive_test="tests.test_omnibus_and_pple.TestPpleV1Fixtures.test_epoch4_chaining_class_a_and_class_c_and_edge_wasm",
        negative_test="tests.test_omnibus_and_pple.TestPpleV1Fixtures.test_negative_epoch4_unverified_class_a_and_bad_class_c_and_wrong_base_rejected",
        description="Disables Class C trust_tier quarantine check in Epoch-4 PPLE v1 builder",
    ),
    GuardMutant(
        mutant_id="pple_epoch4_base_epoch_chain_check_disabled",
        rel_path="campaigns/pple_fixtures.py",
        anchor="    if last_base_ep.epoch_id != 3 or last_base_ep.episode_id < MIN_EPOCH3_LAST_EPISODE_ID:",
        replacement="    if False and (last_base_ep.epoch_id != 3 or last_base_ep.episode_id < MIN_EPOCH3_LAST_EPISODE_ID):",
        positive_test="tests.test_omnibus_and_pple.TestPpleV1Fixtures.test_epoch4_chaining_class_a_and_class_c_and_edge_wasm",
        negative_test="tests.test_omnibus_and_pple.TestPpleV1Fixtures.test_negative_epoch4_unverified_class_a_and_bad_class_c_and_wrong_base_rejected",
        description="Disables Epoch 1-3 base chain check (epoch_id==3, episode_id>=31) before appending Epoch 4",
    ),
    GuardMutant(
        mutant_id="pple_epoch4_class_a_noetheron_bool_rejected_disabled",
        rel_path="campaigns/pple_fixtures.py",
        anchor=(
            "        isinstance(item.noetheron_rc, bool)\n"
            "        or not isinstance(item.noetheron_rc, int)\n"
            "        or item.noetheron_rc != 0\n"
            "        or isinstance(item.noetheron_flags, bool)\n"
            "        or not isinstance(item.noetheron_flags, int)\n"
            "        or item.noetheron_flags != 0"
        ),
        replacement="        item.noetheron_rc != 0 or item.noetheron_flags != 0",
        positive_test="tests.test_omnibus_and_pple.TestPpleV1Fixtures.test_epoch4_chaining_class_a_and_class_c_and_edge_wasm",
        negative_test="tests.test_omnibus_and_pple.TestPpleV1Fixtures.test_negative_epoch4_unverified_class_a_and_bad_class_c_and_wrong_base_rejected",
        description="Allows bool False to bypass noetheron_rc/noetheron_flags == 0 check in validate_epoch4_class_a_closure",
    ),
    # --- campaigns/wave3_kernel_replay_loop.py (100%-leaf forward invariance & pre-registered margins) ---
    GuardMutant(
        mutant_id="wave3_preregistered_margin_guard_disabled",
        rel_path="campaigns/wave3_kernel_replay_loop.py",
        anchor="    if bundle.eta_clf_q20 != PREREGISTERED_ETA_CLF_Q20 or bundle.eta_cbf_q20 != PREREGISTERED_ETA_CBF_Q20:",
        replacement="    if False and (bundle.eta_clf_q20 != PREREGISTERED_ETA_CLF_Q20 or bundle.eta_cbf_q20 != PREREGISTERED_ETA_CBF_Q20):",
        positive_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_preregistered_contract_positive",
        negative_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_preregistered_contract_rejects_posthoc_tightening_and_schur_violation",
        description="Disables pre-registered CLF/CBF margin lock in campaigns.wave3_kernel_replay_loop",
    ),
    GuardMutant(
        mutant_id="wave3_transverse_tube_invariance_guard_disabled",
        rel_path="campaigns/wave3_kernel_replay_loop.py",
        anchor="        if vnext_q3 > limit_q3:\n            all_ok = False",
        replacement="        if False and vnext_q3 > limit_q3:\n            all_ok = False",
        positive_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_transverse_tube_forward_invariance_positive",
        negative_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_mutant_tube_escape_rejected_fail_closed",
        description="Disables per-DOF transverse-tube forward invariance guard in campaigns.wave3_kernel_replay_loop",
    ),
    GuardMutant(
        mutant_id="wave3_slice_containment_guard_disabled",
        rel_path="campaigns/wave3_kernel_replay_loop.py",
        anchor=(
            "    clfcbf_ok = (dv_total_ub <= -bundle.eta_clf_q20) and (dh_lb >= bundle.eta_cbf_q20)\n"
            "    ok = clfcbf_ok\n"
            "    if check_forward_invariance:\n"
            "        if not slice_in_region:\n"
            "            ok = False"
        ),
        replacement=(
            "    clfcbf_ok = (dv_total_ub <= -bundle.eta_clf_q20) and (dh_lb >= bundle.eta_cbf_q20)\n"
            "    ok = clfcbf_ok\n"
            "    if check_forward_invariance:\n"
            "        if False and not slice_in_region:\n"
            "            ok = False"
        ),
        positive_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_transverse_tube_forward_invariance_positive",
        negative_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_slice_containment_rejects_slice_escape",
        description="Disables phase-slice containment guard in campaigns.wave3_kernel_replay_loop",
    ),
    GuardMutant(
        mutant_id="wave3_full_leaf_shard_coverage_guard_disabled",
        rel_path="campaigns/wave3_kernel_replay_loop.py",
        anchor="        if len(flattened) != len(expected):",
        replacement="        if False and len(flattened) != len(expected):",
        positive_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_full_leaf_sharded_coverage_positive",
        negative_test="tests.test_wave3_kernel_replay_loop.TestWave3KernelReplayLoop.test_full_leaf_sharded_coverage_rejects_dropped_leaf",
        description="Disables 100% full-leaf shard coverage check in campaigns.wave3_kernel_replay_loop",
    ),
    # --- campaigns/conjecture_falsifier.py (ForgeFalsifier Wave 2) ---
    GuardMutant(
        mutant_id="cf_w2_nanoda_proves_target_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor='    if cert_receipt.get("nanoda_proves_target") is not True:\n        raise FalsifierError("Wave 2 receipt requires nanoda_proves_target == True")',
        replacement='    if False and cert_receipt.get("nanoda_proves_target") is not True:\n        raise FalsifierError("Wave 2 receipt requires nanoda_proves_target == True")',
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_triple_kernel_receipt_accepts_clean_receipt",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_triple_kernel_receipt_rejects_missing_proves_target_changed_builtins_or_lean",
        description="Disables nanoda_proves_target == True gate in ForgeFalsifier Wave 2 triple-kernel receipt validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_nanoda_changed_builtins_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor="    if not isinstance(changed_b, list) or changed_b != []:\n        raise FalsifierError(",
        replacement="    if False and (not isinstance(changed_b, list) or changed_b != []):\n        raise FalsifierError(",
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_triple_kernel_receipt_accepts_clean_receipt",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_triple_kernel_receipt_rejects_missing_proves_target_changed_builtins_or_lean",
        description="Disables empty changed_builtins check in ForgeFalsifier Wave 2 triple-kernel receipt validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_lean_v437_checked_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor='    if cert_receipt.get("lean_v437_checked") is not True:\n        raise FalsifierError("Wave 2 receipt requires stock Lean v4.37.0 empty-env check (lean_v437_checked == True)")',
        replacement='    if False and cert_receipt.get("lean_v437_checked") is not True:\n        raise FalsifierError("Wave 2 receipt requires stock Lean v4.37.0 empty-env check (lean_v437_checked == True)")',
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_triple_kernel_receipt_accepts_clean_receipt",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_triple_kernel_receipt_rejects_missing_proves_target_changed_builtins_or_lean",
        description="Disables stock Lean v4.37.0 empty-env check in ForgeFalsifier Wave 2 triple-kernel receipt validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_lean_rat_bridge_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor='    if cert_receipt.get("lean_rat_bridge_verified") is not True:\n        raise FalsifierError("Wave 2 receipt requires concrete RatFalsifier.lean lift (lean_rat_bridge_verified == True)")',
        replacement='    if False and cert_receipt.get("lean_rat_bridge_verified") is not True:\n        raise FalsifierError("Wave 2 receipt requires concrete RatFalsifier.lean lift (lean_rat_bridge_verified == True)")',
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_triple_kernel_receipt_accepts_clean_receipt",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_triple_kernel_receipt_rejects_missing_proves_target_changed_builtins_or_lean",
        description="Disables RatFalsifier.lean bridge verification check in ForgeFalsifier Wave 2 triple-kernel receipt validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_kcbs_orthogonality_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor='        if dot != 0:\n            raise FalsifierError(\n                f"KCBS 5-cycle orthogonality violated: u_{idx} . u_{nxt} = {dot} != 0"\n            )',
        replacement='        if False and dot != 0:\n            raise FalsifierError(\n                f"KCBS 5-cycle orthogonality violated: u_{idx} . u_{nxt} = {dot} != 0"\n            )',
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_validators_accept_all_five_canonical_witnesses",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_kcbs_validator_rejects_non_orthogonal_and_classical_witnesses",
        description="Disables exact KCBS 5-cycle orthogonality check in campaigns.conjecture_falsifier",
    ),
    GuardMutant(
        mutant_id="cf_w2_magic_pauli_commutation_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor="        if _mat4_mul_int(m1, m2) != _mat4_mul_int(m2, m1):\n            raise FalsifierError(",
        replacement="        if False and _mat4_mul_int(m1, m2) != _mat4_mul_int(m2, m1):\n            raise FalsifierError(",
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_validators_accept_all_five_canonical_witnesses",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_magic_validator_rejects_non_commuting_mismatch_and_non_breach",
        description="Disables exact Pauli stabilizer commutation check in ForgeFalsifier Wave 2 magic validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_word6_trace_negativity_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor='    if tr_val >= 0:\n        raise FalsifierError(\n            f"Matrix word-6 witness fails Tr(A^2 B^2 A B) < 0: trace={tr_val} >= 0"\n        )',
        replacement='    if False and tr_val >= 0:\n        raise FalsifierError(\n            f"Matrix word-6 witness fails Tr(A^2 B^2 A B) < 0: trace={tr_val} >= 0"\n        )',
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_validators_accept_all_five_canonical_witnesses",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_word6_validator_rejects_commuting_psd_pair",
        description="Disables exact Tr(A^2 B^2 A B) < 0 check in ForgeFalsifier Wave 2 word-6 matrix trace validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_qca_ir_ball_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor="    if 4 * k2_num > d2:\n        raise FalsifierError(",
        replacement="    if False and 4 * k2_num > d2:\n        raise FalsifierError(",
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_validators_accept_all_five_canonical_witnesses",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_bcc_qca_validator_rejects_non_circle_out_of_ir_and_coordinate_axis",
        description="Disables IR ball |k|^2 <= 1/4 bound in ForgeFalsifier Wave 2 BCC QCA LIV validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_i3322_tight_ceiling_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor="    if I3322_WAVE2_CEILING_DEN * num <= I3322_WAVE2_CEILING_NUM * den:\n        raise FalsifierError(",
        replacement="    if False and I3322_WAVE2_CEILING_DEN * num <= I3322_WAVE2_CEILING_NUM * den:\n        raise FalsifierError(",
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_validators_accept_all_five_canonical_witnesses",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_i3322_tightened_validator_rejects_wave1_d15_and_below_ceiling_d17",
        description="Disables tightened I_3322 ceiling breach check in ForgeFalsifier Wave 2 validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_colab_slot_u2_lock_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor='    if clean_slot != FALSIFIER_SLOT:\n        violations.append(f"wave2_slot_must_be_u2: got {slot!r}")',
        replacement='    if False and clean_slot != FALSIFIER_SLOT:\n        violations.append(f"wave2_slot_must_be_u2: got {slot!r}")',
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_colab_plan_accepts_valid_u2_phase2",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_colab_plan_blocks_violations",
        description="Disables U2 Colab slot lock in ForgeFalsifier Wave 2 plan validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_colab_protected_session_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor="    if is_wave2_protected_session(clean):\n        raise SiblingSessionProtectionError(",
        replacement="    if False and is_wave2_protected_session(clean):\n        raise SiblingSessionProtectionError(",
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_colab_plan_accepts_valid_u2_phase2",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_colab_plan_blocks_violations",
        description="Disables protected sibling Colab session firewall in ForgeFalsifier Wave 2 validator",
    ),
    GuardMutant(
        mutant_id="cf_w2_colab_fp64_sku_disabled",
        rel_path="campaigns/conjecture_falsifier.py",
        anchor="        if bool(requires_fp64) and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:\n            violations.append(",
        replacement="        if False and bool(requires_fp64) and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:\n            violations.append(",
        positive_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_colab_plan_accepts_valid_u2_phase2",
        negative_test="tests.test_conjecture_falsifier_wave2.TestConjectureFalsifierWave2Guards.test_wave2_colab_plan_blocks_violations",
        description="Disables FP64 GPU SKU allowlist (a100/h100 only) in ForgeFalsifier Wave 2 Colab plan validator",
    ),
    # --- campaigns/metal_smt_silicon_fuzz.py & campaigns/overnight_combo_a_sweep.py (Empirical & Metal re-measurement) ---
    GuardMutant(
        mutant_id="metal_fuzz_colab_slot_allowlist_disabled",
        rel_path="campaigns/metal_smt_silicon_fuzz.py",
        anchor="    if slot_clean not in ALLOWED_COLAB_SLOTS:",
        replacement="    if False and slot_clean not in ALLOWED_COLAB_SLOTS:",
        positive_test="tests.test_metal_smt_silicon_fuzz.TestMetalSmtSiliconFuzzGuards.test_colab_only_accepts_u2_zero_gcp",
        negative_test="tests.test_metal_smt_silicon_fuzz.TestMetalSmtSiliconFuzzGuards.test_colab_only_rejects_invalid_slot",
        description="Disables Colab slot allowlist in campaigns.metal_smt_silicon_fuzz",
    ),
    GuardMutant(
        mutant_id="lab_sweep_c3a_57_files_guard_disabled",
        rel_path="campaigns/overnight_combo_a_sweep.py",
        anchor="    if isinstance(f_done, bool) or isinstance(f_tot, bool) or int(f_done) != 57 or int(f_tot) != 57:",
        replacement="    if False and (isinstance(f_done, bool) or isinstance(f_tot, bool) or int(f_done) != 57 or int(f_tot) != 57):",
        positive_test="tests.test_burst_f07_combo_a_worker.TestComboAWorker.test_lab_sweep_snapshot_accepts_honest_lanes",
        negative_test="tests.test_burst_f07_combo_a_worker.TestComboAWorker.test_lab_sweep_snapshot_rejects_c3a_incomplete_files",
        description="Disables 57/57 CERN CMS file completeness check in campaigns.overnight_combo_a_sweep",
    ),
    GuardMutant(
        mutant_id="lab_sweep_c2_circular_savi_guard_disabled",
        rel_path="campaigns/overnight_combo_a_sweep.py",
        anchor='    if "savi_log10_wealth" in c2 or "savi_trajectory" in c2:',
        replacement='    if False and ("savi_log10_wealth" in c2 or "savi_trajectory" in c2):',
        positive_test="tests.test_burst_f07_combo_a_worker.TestComboAWorker.test_lab_sweep_snapshot_accepts_honest_lanes",
        negative_test="tests.test_burst_f07_combo_a_worker.TestComboAWorker.test_lab_sweep_snapshot_rejects_circular_c2_savi",
        description="Disables circular GR remnant SAVI key quarantine in campaigns.overnight_combo_a_sweep",
    ),
    GuardMutant(
        mutant_id="lab_sweep_c4_live_rhat_guard_disabled",
        rel_path="campaigns/overnight_combo_a_sweep.py",
        anchor="        if rh is None or isinstance(rh, bool) or not isinstance(rh, (int, float)) or not _m.isfinite(float(rh)) or float(rh) > 1.05:",
        replacement="        if False and (rh is None or isinstance(rh, bool) or not isinstance(rh, (int, float)) or not _m.isfinite(float(rh)) or float(rh) > 1.05):",
        positive_test="tests.test_burst_f07_combo_a_worker.TestComboAWorker.test_lab_sweep_snapshot_accepts_honest_lanes",
        negative_test="tests.test_burst_f07_combo_a_worker.TestComboAWorker.test_lab_sweep_snapshot_rejects_invalid_c4_rhat",
        description="Disables live 4-chain NUTS split R-hat <= 1.05 check in campaigns.overnight_combo_a_sweep",
    ),
    GuardMutant(
        mutant_id="lab_sweep_c4_desi_transpose_guard_disabled",
        rel_path="campaigns/overnight_combo_a_sweep.py",
        anchor='    if neg_c4.get("desi_dr2_z233_transpose_rejected") is not True:',
        replacement='    if False and neg_c4.get("desi_dr2_z233_transpose_rejected") is not True:',
        positive_test="tests.test_burst_f07_combo_a_worker.TestComboAWorker.test_lab_sweep_snapshot_accepts_honest_lanes",
        negative_test="tests.test_burst_f07_combo_a_worker.TestComboAWorker.test_lab_sweep_snapshot_rejects_missing_desi_transpose_control",
        description="Disables DESI DR2 z=2.330 transpose negative-control check in campaigns.overnight_combo_a_sweep",
    ),
    # --- control/lifted_systems.py & control/lifted_lean_emit.py (CartPole closed loop & Lean emitter) ---
    GuardMutant(
        mutant_id="cartpole_loop_rounding_bound_guard_disabled",
        rel_path="control/lifted_systems.py",
        anchor="    if actuator_error < min_err:",
        replacement="    if False and actuator_error < min_err:",
        positive_test="tests.test_cartpole_lifted.TestCartPoleLiftedLoop.test_exact_rounding_bound_and_actuator_error_guard_positive",
        negative_test="tests.test_cartpole_lifted.TestCartPoleLiftedLoop.test_actuator_error_below_rounding_bound_rejected",
        description="Disables exact integer rounding-error floor check on actuator_error in cartpole_loop",
    ),
    GuardMutant(
        mutant_id="lifted_lean_emit_invalid_cert_guard_disabled",
        rel_path="control/lifted_lean_emit.py",
        anchor="    if errors:\n        raise ValueError(f\"refusing to emit invalid certificate: {errors}\")",
        replacement="    if False and errors:\n        raise ValueError(f\"refusing to emit invalid certificate: {errors}\")",
        positive_test="tests.test_cartpole_lifted.TestLiftedLeanEmitter.test_emitter_positive_and_matches_cartpole_lean",
        negative_test="tests.test_cartpole_lifted.TestLiftedLeanEmitter.test_emitter_rejects_invalid_certificate",
        description="Disables fail-closed explain_check certificate rejection in control.lifted_lean_emit.emit_cert_lean",
    ),
    GuardMutant(
        mutant_id="lifted_lean_emit_sys_dims_guard_disabled",
        rel_path="control/lifted_lean_emit.py",
        anchor="    if system.n <= 0 or len(system.out) != system.n or len(system.p) != system.n:",
        replacement="    if False and (system.n <= 0 or len(system.out) != system.n or len(system.p) != system.n):",
        positive_test="tests.test_cartpole_lifted.TestLiftedLeanEmitter.test_emitter_positive_and_matches_cartpole_lean",
        negative_test="tests.test_cartpole_lifted.TestLiftedLeanEmitter.test_emitter_rejects_invalid_system_dimensions_and_unknown_terms",
        description="Disables LiftedSystem dimension parity check in control.lifted_lean_emit.emit_sys_lean",
    ),
    # --- guards/benchmark40_guard.py & forge/benchmark40.py (FORGE-3 40-goal hash-locked benchmark) ---
    GuardMutant(
        mutant_id="benchmark40_proof_stripped_flag_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor='    if goal.get("proof_stripped") is not True:\n        raise ProofLeakageError(',
        replacement='    if False and goal.get("proof_stripped") is not True:\n        raise ProofLeakageError(',
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_proof_stripped_flag_false_rejected",
        description="Disables proof_stripped == True check in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_leaked_proof_body_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor='    if body_tokens not in (["by", "sorry"], ["sorry"]):\n        raise ProofLeakageError(',
        replacement='    if False and body_tokens not in (["by", "sorry"], ["sorry"]):\n        raise ProofLeakageError(',
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_leaked_proof_body_and_hint_keys_rejected",
        description="Disables proof-body tactic leakage check after ':=' in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_self_module_import_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor="        if source_module and imp_s == source_module:\n            raise ProofLeakageError(",
        replacement="        if False and source_module and imp_s == source_module:\n            raise ProofLeakageError(",
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_self_module_import_and_unsafe_context_rejected",
        description="Disables self-module import leakage check in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_escape_hatch_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor="    if _FORBIDDEN_ESCAPE_HATCH_RE.search(cleaned):\n        raise ProofLeakageError(",
        replacement="    if False and _FORBIDDEN_ESCAPE_HATCH_RE.search(cleaned):\n        raise ProofLeakageError(",
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_escape_hatch_and_vacuous_statement_rejected",
        description="Disables forbidden escape-hatch check in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_post_dec1_date_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor="        if not _ISO_DATE_RE.match(d_val) or d_val < MIN_COMMIT_DATE or d_val > MAX_COMMIT_DATE:\n            raise ManifestIntegrityError(",
        replacement="        if False and (not _ISO_DATE_RE.match(d_val) or d_val < MIN_COMMIT_DATE or d_val > MAX_COMMIT_DATE):\n            raise ManifestIntegrityError(",
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_pre_dec1_commit_date_and_bad_sha_rejected",
        description="Disables post-2026-12-01 commit date window check in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_existing_overlap_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor='    if overlaps:\n        raise ManifestIntegrityError(\n            f"FORGE-3 benchmark overlaps existing benchmark ID(s): {sorted(set(overlaps))}."\n        )',
        replacement='    if False and overlaps:\n        raise ManifestIntegrityError(\n            f"FORGE-3 benchmark overlaps existing benchmark ID(s): {sorted(set(overlaps))}."\n        )',
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_existing_benchmark_overlap_rejected",
        description="Disables existing-benchmark ID overlap check in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_per_difficulty_tier_count_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor="        if len(items) != REQUIRED_PER_DIFFICULTY:\n            raise ManifestIntegrityError(",
        replacement="        if False and len(items) != REQUIRED_PER_DIFFICULTY:\n            raise ManifestIntegrityError(",
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_imbalanced_difficulty_tiers_rejected",
        description="Disables exact 10-per-difficulty-tier balance check in guards.benchmark40_guard.assign_hash_locked_split",
    ),
    GuardMutant(
        mutant_id="benchmark40_split_hash_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor='        if str(g.get("split_hash", "")) != expected_hash:\n            raise ManifestIntegrityError(',
        replacement='        if False and str(g.get("split_hash", "")) != expected_hash:\n            raise ManifestIntegrityError(',
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_tampered_split_hash_rejected",
        description="Disables deterministic SHA-256 split_hash parity check in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_split_assignment_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor='        if str(g.get("split", "")) != expected_split:\n            raise ManifestIntegrityError(',
        replacement='        if False and str(g.get("split", "")) != expected_split:\n            raise ManifestIntegrityError(',
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_tampered_split_assignment_rejected",
        description="Disables hash-locked practice/held_out_test split assignment check in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_manifest_sha256_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor="    if not _HEX64_RE.match(recorded_manifest_sha) or recorded_manifest_sha != recomputed_manifest_sha:\n        raise ManifestIntegrityError(",
        replacement="    if False and (not _HEX64_RE.match(recorded_manifest_sha) or recorded_manifest_sha != recomputed_manifest_sha):\n        raise ManifestIntegrityError(",
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_frozen_manifest_valid_and_deterministic_hash_split",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_tampered_manifest_sha256_rejected",
        description="Disables manifest SHA-256 integrity check in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_held_out_id_leakage_guard_disabled",
        rel_path="guards/benchmark40_guard.py",
        anchor='        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(hid)}(?![A-Za-z0-9_])", joined):\n            raise HeldOutSplitLeakageError(',
        replacement='        if False and re.search(rf"(?<![A-Za-z0-9_]){re.escape(hid)}(?![A-Za-z0-9_])", joined):\n            raise HeldOutSplitLeakageError(',
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_guard_practice_cache_write_accepts_practice_payload",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_held_out_goal_id_blocked_from_sim_and_tuning_cache",
        description="Disables HeldOutSplitLeakageError goal-ID firewall in guards.benchmark40_guard",
    ),
    GuardMutant(
        mutant_id="benchmark40_held_out_accessor_ack_guard_disabled",
        rel_path="forge/benchmark40.py",
        anchor="    if sealed_eval_ack is not True:\n        raise HeldOutSplitLeakageError(",
        replacement="    if False and sealed_eval_ack is not True:\n        raise HeldOutSplitLeakageError(",
        positive_test="tests.test_forge3_benchmark40.TestForge3Benchmark40Positive.test_practice_accessor_and_sim_ledger_positive_workflow",
        negative_test="tests.test_forge3_benchmark40.TestForge3Benchmark40NegativeControls.test_held_out_accessor_closed_without_ack",
        description="Disables closed-by-default sealed_eval_ack lock in forge.benchmark40.get_held_out_test_goals",
    ),
    # --- campaigns/gpu8_sbi18d_calibration_repeat.py (GPU-8 18D affine_ensemble_5x calibration repeat) ---
    GuardMutant(
        mutant_id="gpu8_chi2_threshold_lock_disabled",
        rel_path="campaigns/gpu8_sbi18d_calibration_repeat.py",
        anchor=(
            "    if (\n"
            "        abs(chi2_thr - LOCKED_CHI2_THRESHOLD) > 1e-6\n"
            "        or int(proto.get(\"df_resid\", -1)) != LOCKED_DF_RESID\n"
            "        or abs(float(proto.get(\"chi2_quantile\", -1.0)) - LOCKED_CHI2_QUANTILE) > 1e-12\n"
            "    ):"
        ),
        replacement=(
            "    if False and (\n"
            "        abs(chi2_thr - LOCKED_CHI2_THRESHOLD) > 1e-6\n"
            "        or int(proto.get(\"df_resid\", -1)) != LOCKED_DF_RESID\n"
            "        or abs(float(proto.get(\"chi2_quantile\", -1.0)) - LOCKED_CHI2_QUANTILE) > 1e-12\n"
            "    ):"
        ),
        positive_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_honest_fail_and_pass_smoke_reports_both_accepted",
        negative_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_moved_chi2_threshold_rejected",
        description="Disables immutable chi2_threshold=25.18817957197117 lock in campaigns.gpu8_sbi18d_calibration_repeat",
    ),
    GuardMutant(
        mutant_id="gpu8_fpr_alpha_lock_disabled",
        rel_path="campaigns/gpu8_sbi18d_calibration_repeat.py",
        anchor=(
            "    if (\n"
            "        abs(alpha - LOCKED_ID_FPR_ALPHA) > 1e-12\n"
            "        or str(proto.get(\"rejection_operator\", \"\")) != LOCKED_REJECTION_OP\n"
            "    ):"
        ),
        replacement=(
            "    if False and (\n"
            "        abs(alpha - LOCKED_ID_FPR_ALPHA) > 1e-12\n"
            "        or str(proto.get(\"rejection_operator\", \"\")) != LOCKED_REJECTION_OP\n"
            "    ):"
        ),
        positive_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_honest_fail_and_pass_smoke_reports_both_accepted",
        negative_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_moved_fpr_alpha_or_operator_rejected",
        description="Disables immutable id_fpr_alpha=0.05 and '>' operator lock in campaigns.gpu8_sbi18d_calibration_repeat",
    ),
    GuardMutant(
        mutant_id="gpu8_hyperparams_and_min_trials_lock_disabled",
        rel_path="campaigns/gpu8_sbi18d_calibration_repeat.py",
        anchor=(
            "    if (\n"
            "        primary_n < MIN_PRIMARY_TRIALS\n"
            "        or primary_n != PRIMARY_N_TRIALS"
        ),
        replacement=(
            "    if False and (\n"
            "        primary_n < MIN_PRIMARY_TRIALS\n"
            "        or primary_n != PRIMARY_N_TRIALS"
        ),
        positive_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_honest_fail_and_pass_smoke_reports_both_accepted",
        negative_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_altered_hyperparams_or_small_n_rejected",
        description="Disables minimum trial count and immutable estimator hyperparameter lock in campaigns.gpu8_sbi18d_calibration_repeat",
    ),
    GuardMutant(
        mutant_id="gpu8_trial_seed_completeness_guard_disabled",
        rel_path="campaigns/gpu8_sbi18d_calibration_repeat.py",
        anchor="    if len(trials) != expected_n_trials or observed_seeds != expected_seeds:",
        replacement="    if False and (len(trials) != expected_n_trials or observed_seeds != expected_seeds):",
        positive_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_honest_fail_and_pass_smoke_reports_both_accepted",
        negative_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_selective_trial_filtering_and_skipped_seeds_rejected",
        description="Disables contiguous pre-registered trial seed completeness check in campaigns.gpu8_sbi18d_calibration_repeat",
    ),
    GuardMutant(
        mutant_id="gpu8_per_trial_relabeling_guard_disabled",
        rel_path="campaigns/gpu8_sbi18d_calibration_repeat.py",
        anchor="        if not isinstance(reported_rejected, bool) or reported_rejected != expected_rejected:",
        replacement="        if False and (not isinstance(reported_rejected, bool) or reported_rejected != expected_rejected):",
        positive_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_honest_fail_and_pass_smoke_reports_both_accepted",
        negative_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_per_trial_threshold_relabeling_rejected",
        description="Disables per-trial best_chi2 > chi2_threshold relabeling guard in campaigns.gpu8_sbi18d_calibration_repeat",
    ),
    GuardMutant(
        mutant_id="gpu8_replicate_completeness_guard_disabled",
        rel_path="campaigns/gpu8_sbi18d_calibration_repeat.py",
        anchor=(
            "    if not isinstance(replicates, list) or [\n"
            "        r.get(\"replicate_id\") for r in replicates if isinstance(r, Mapping)\n"
            "    ] != expected_rep_ids:"
        ),
        replacement=(
            "    if False and (not isinstance(replicates, list) or [\n"
            "        r.get(\"replicate_id\") for r in replicates if isinstance(r, Mapping)\n"
            "    ] != expected_rep_ids):"
        ),
        positive_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_honest_fail_and_pass_smoke_reports_both_accepted",
        negative_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_dropped_retraining_replicate_rejected",
        description="Disables independent retraining replicate completeness guard in campaigns.gpu8_sbi18d_calibration_repeat",
    ),
    GuardMutant(
        mutant_id="gpu8_honest_verdict_fidelity_guard_disabled",
        rel_path="campaigns/gpu8_sbi18d_calibration_repeat.py",
        anchor=(
            "        if (\n"
            "            stats.get(\"gate_passed\") is not expected_stats[\"gate_passed\"]\n"
            "            or stats.get(\"calibration_verdict\") != expected_stats[\"calibration_verdict\"]\n"
            "        ):"
        ),
        replacement=(
            "        if False and (\n"
            "            stats.get(\"gate_passed\") is not expected_stats[\"gate_passed\"]\n"
            "            or stats.get(\"calibration_verdict\") != expected_stats[\"calibration_verdict\"]\n"
            "        ):"
        ),
        positive_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_honest_fail_and_pass_smoke_reports_both_accepted",
        negative_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_dishonest_verdict_on_failing_fpr_rejected",
        description="Disables honest gate_passed and calibration_verdict fidelity guard in campaigns.gpu8_sbi18d_calibration_repeat",
    ),
    GuardMutant(
        mutant_id="gpu8_class_c_and_flavio_anchor_guard_disabled",
        rel_path="campaigns/gpu8_sbi18d_calibration_repeat.py",
        anchor=(
            "    if (\n"
            "        report.get(\"trust_tier\") != REQUIRED_CLASS_C_TRUST_TIER\n"
            "        or report.get(\"epistemic_class\") != EPISTEMIC_CLASS_C_QUARANTINED\n"
            "        or report.get(\"kernel_authority\") != KERNEL_AUTHORITY_FORGE\n"
            "        or report.get(\"flavio_live_anchored\") is not True\n"
            "        or int(report.get(\"flavio_anchored_obs\", -1)) != LOCKED_FLAVIO_ANCHORED_OBS\n"
            "    ):"
        ),
        replacement=(
            "    if False and (\n"
            "        report.get(\"trust_tier\") != REQUIRED_CLASS_C_TRUST_TIER\n"
            "        or report.get(\"epistemic_class\") != EPISTEMIC_CLASS_C_QUARANTINED\n"
            "        or report.get(\"kernel_authority\") != KERNEL_AUTHORITY_FORGE\n"
            "        or report.get(\"flavio_live_anchored\") is not True\n"
            "        or int(report.get(\"flavio_anchored_obs\", -1)) != LOCKED_FLAVIO_ANCHORED_OBS\n"
            "    ):"
        ),
        positive_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_honest_fail_and_pass_smoke_reports_both_accepted",
        negative_test="tests.test_gpu8_sbi18d_calibration_repeat.TestGpu8CalibrationRepeat.test_class_c_quarantine_and_flavio_anchor_violations_rejected",
        description="Disables Class-C quarantine and live flavio anchor check in campaigns.gpu8_sbi18d_calibration_repeat",
    ),
)

_STAGE_DIRS: tuple[str, ...] = ("guards", "tests", "control", "wave2", "campaigns", "forge", "tools")
_STAGE_FILES: tuple[str, ...] = ("pyproject.toml",)


def _ignore_copy(_src: str, names: list[str]) -> set[str]:
    return {n for n in names if n in ("__pycache__", ".git", ".pytest_cache", "out") or n.endswith(".pyc")}


def _stage_repo_copy(repo: Path, dst: Path) -> None:
    for d in _STAGE_DIRS:
        src_d = repo / d
        if src_d.is_dir():
            shutil.copytree(src_d, dst / d, ignore=_ignore_copy)
    for f in _STAGE_FILES:
        src_f = repo / f
        if src_f.is_file():
            shutil.copy2(src_f, dst / f)


def _run_unittest(work_dir: Path, test_id: str, timeout_s: int = 30) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_dir)
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, "-B", "-m", "unittest", test_id],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def _evaluate_single_mutant(
    base_stage: Path, mutant: GuardMutant, timeout_s: int = 30
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"pp-mut-{mutant.mutant_id}-") as td:
        m_dir = Path(td) / "repo"
        shutil.copytree(base_stage, m_dir)
        target_file = m_dir / mutant.rel_path
        if not target_file.is_file():
            return {
                "mutant_id": mutant.mutant_id,
                "status": "error_missing_file",
                "killed": False,
                "detail": f"Missing file: {mutant.rel_path}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        src = target_file.read_text(encoding="utf-8")
        count = src.count(mutant.anchor)
        if count != 1:
            return {
                "mutant_id": mutant.mutant_id,
                "status": "error_anchor_mismatch",
                "killed": False,
                "detail": f"Expected anchor to match exactly once in {mutant.rel_path}, matched {count} times",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        mutated_src = src.replace(mutant.anchor, mutant.replacement, 1)
        target_file.write_text(mutated_src, encoding="utf-8")

        try:
            py_compile.compile(str(target_file), doraise=True)
        except py_compile.PyCompileError as exc:
            return {
                "mutant_id": mutant.mutant_id,
                "status": "error_syntax",
                "killed": False,
                "detail": f"Mutated file failed py_compile: {exc}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        pos = _run_unittest(m_dir, mutant.positive_test, timeout_s=timeout_s)
        if pos.returncode != 0:
            return {
                "mutant_id": mutant.mutant_id,
                "status": "error_positive_control_failed",
                "killed": False,
                "detail": (pos.stderr or pos.stdout)[-400:],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        neg = _run_unittest(m_dir, mutant.negative_test, timeout_s=timeout_s)
        if neg.returncode == 0:
            return {
                "mutant_id": mutant.mutant_id,
                "status": "survived",
                "killed": False,
                "detail": f"Mutant SURVIVED negative test {mutant.negative_test}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        # Distinguish genuine assertion failure from accidental ImportError/SyntaxError
        neg_out = neg.stderr or neg.stdout
        if "SyntaxError:" in neg_out or "ModuleNotFoundError:" in neg_out or "ImportError:" in neg_out:
            return {
                "mutant_id": mutant.mutant_id,
                "status": "error_negative_import_or_syntax",
                "killed": False,
                "detail": neg_out[-400:],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        # An undefined name means that the replacement itself is broken. Other crashes (a division by zero, an index
        # out of range) are what a missing guard leads to; the positive test shows that valid inputs still work.
        if re.search(r"^(?:NameError|UnboundLocalError): ", neg_out, re.MULTILINE):
            return {
                "mutant_id": mutant.mutant_id,
                "status": "error_negative_undefined_name",
                "killed": False,
                "detail": neg_out[-400:],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        return {
            "mutant_id": mutant.mutant_id,
            "status": "killed",
            "killed": True,
            "detail": mutant.description,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


def run_guard_mutation_suite(
    repo: Path,
    mutants: Sequence[GuardMutant] = GUARD_MUTANTS,
    *,
    workers: int = 4,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Execute the full guard-mutation verification suite in isolated temp copies."""
    repo = repo.resolve()
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="pp-guard-mut-base-") as base_td:
        base_stage = Path(base_td) / "base"
        base_stage.mkdir()
        _stage_repo_copy(repo, base_stage)

        # Step 0: Verify unmodified baseline passes every referenced positive & negative test.
        # A skipped test passes too, but it controls nothing.
        baseline_tests = sorted(
            {m.positive_test for m in mutants} | {m.negative_test for m in mutants}
        )

        def failure(tid: str) -> dict[str, str] | None:
            proc = _run_unittest(base_stage, tid, timeout_s=timeout_s)
            if proc.returncode != 0 or "(skipped=" in proc.stderr:
                return {"test_id": tid, "detail": (proc.stderr or proc.stdout)[-400:]}
            return None

        max_w = max(1, min(workers, len(mutants)))
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            baseline_failures = [f for f in ex.map(failure, baseline_tests) if f]

        if baseline_failures:
            return {
                "schema": "physproof-guard-mutation/v1",
                "ok": False,
                "baseline_ok": False,
                "baseline_failures": baseline_failures,
                "total": len(mutants),
                "killed": 0,
                "survived": 0,
                "errors": len(mutants),
                "kill_rate": 0.0,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000, 1),
                "results": [],
            }

        results_by_id: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            futs = {
                ex.submit(_evaluate_single_mutant, base_stage, m, timeout_s): m
                for m in mutants
            }
            for fut in as_completed(futs):
                res = fut.result()
                results_by_id[res["mutant_id"]] = res

    ordered = [results_by_id[m.mutant_id] for m in mutants]
    killed = sum(1 for r in ordered if r["status"] == "killed")
    survived = sum(1 for r in ordered if r["status"] == "survived")
    errors = len(ordered) - killed - survived
    kill_rate = (killed / len(ordered)) if ordered else 1.0

    return {
        "schema": "physproof-guard-mutation/v1",
        "ok": killed == len(ordered) and len(ordered) > 0,
        "baseline_ok": True,
        "baseline_failures": [],
        "total": len(ordered),
        "killed": killed,
        "survived": survived,
        "errors": errors,
        "kill_rate": round(kill_rate, 4),
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000, 1),
        "results": ordered,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pure-stdlib single-guard mutation CI gate for physproof-forge/guards/"
    )
    parser.add_argument("--repo", default=".", help="Path to physproof-forge repository root")
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Optional mutant_id filter (repeat for multiple)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    parser.add_argument("--json", dest="json_out", default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    selected: Sequence[GuardMutant] = GUARD_MUTANTS
    if args.only:
        wanted = set(args.only)
        selected = tuple(m for m in GUARD_MUTANTS if m.mutant_id in wanted)
        unknown = sorted(wanted - {m.mutant_id for m in selected})
        if unknown:
            print(f"ERROR: no cataloged mutant has the id(s) {unknown!r} given with --only", file=sys.stderr)
            return 2

    report = run_guard_mutation_suite(Path(args.repo), selected, workers=args.workers)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not report["baseline_ok"]:
        print("GUARD MUTATION GATE FAILED AT BASELINE:", file=sys.stderr)
        for bf in report["baseline_failures"]:
            print(f"  - {bf['test_id']}: {bf['detail']}", file=sys.stderr)
        return 1

    for r in report["results"]:
        tag = "KILLED" if r["killed"] else r["status"].upper()
        print(f"  [{tag:28s}] {r['mutant_id']} ({r['elapsed_ms']:.0f} ms)")
        if not r["killed"]:
            print(f"      -> {r['detail']}", file=sys.stderr)

    print(
        f"GUARD MUTATION SUMMARY: {report['killed']}/{report['total']} killed "
        f"(survived={report['survived']}, errors={report['errors']}, "
        f"elapsed={report['elapsed_ms']:.0f} ms)"
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
