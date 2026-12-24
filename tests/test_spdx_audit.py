"""Unit tests & fail-closed negative controls for guards/spdx_audit.py (Gate G0-SPDX)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from guards.spdx_audit import audit_pyproject, audit_source_tree


class TestSpdxAudit(unittest.TestCase):
    def test_repo_pyproject_passes(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        ok, errs, summ = audit_pyproject(repo)
        self.assertTrue(ok, errs)
        self.assertTrue(summ["root_dependencies_empty"])

    def test_repo_source_tree_passes(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        ok, errs, _ = audit_source_tree(repo)
        self.assertTrue(ok, errs)

    def test_nonempty_root_deps_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "x"\ndependencies = ["numpy"]\n',
                encoding="utf-8",
            )
            ok, errs, _ = audit_pyproject(root)
            self.assertFalse(ok)
            self.assertTrue(any("dependencies MUST be []" in e for e in errs), errs)

    def test_banned_packages_and_candl_collision_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "x"\ndependencies = []\n'
                '[project.optional-dependencies]\n'
                'wave2-mvw2 = ["autoeft==1.0.1", "candl==0.0.7"]\n',
                encoding="utf-8",
            )
            ok, errs, _ = audit_pyproject(root)
            self.assertFalse(ok)
            self.assertTrue(any("autoeft" in e for e in errs), errs)
            self.assertTrue(any("candl==0.0.7" in e for e in errs), errs)
            self.assertTrue(any("candl-like==2.2.0" in e for e in errs), errs)

    def test_forbidden_source_patterns_and_pii_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "wave2").mkdir()
            (root / "wave2" / "bad.py").write_text(
                "import autoeft\n"
                "x = jax.pure_callback(f, y)\n"
                "url = 'https://data.4tu.nl/articles/123'\n"
                "srd = 'allascii.txt'\n"
                "home = r'C:\\Users\\alice\\secret'\n",
                encoding="utf-8",
            )
            ok, errs, _ = audit_source_tree(root)
            self.assertFalse(ok)
            joined = "\n".join(errs)
            self.assertIn("forbidden_import_autoeft", joined)
            self.assertIn("banned_jax_pure_callback", joined)
            self.assertIn("banned_4tu_dataset", joined)
            self.assertIn("banned_nist_srd_bulk", joined)
            self.assertIn("windows_home_path", joined)

    def test_gpl_permitted_word_boundary_and_zero_flag_invocation_rejected(self) -> None:
        from guards.spdx_audit import PERMISSIVE_TOKEN_RE, COPYLEFT_OR_RESTRICTED_RE, main as spdx_main

        gpl_preamble = (
            "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007. "
            "Everyone is permitted to copy and distribute verbatim copies "
            "of this license document, with no warranty disclaimer."
        )
        # "permitted" contains "mit" and "disclaimer" contains "isc" — MUST NOT match PERMISSIVE_TOKEN_RE!
        self.assertIsNone(PERMISSIVE_TOKEN_RE.search(gpl_preamble))
        self.assertIsNotNone(COPYLEFT_OR_RESTRICTED_RE.search(gpl_preamble))
        self.assertEqual(spdx_main([]), 2)

    def test_build_requires_dep_groups_and_github_dir_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pyproject.toml").write_text(
                '[build-system]\nrequires = ["setuptools>=68", "autoeft==1.0.1"]\n'
                '[project]\nname = "x"\ndependencies = []\n'
                '[dependency-groups]\ndev = ["ultranest>=4.0"]\n',
                encoding="utf-8",
            )
            ok_p, errs_p, _ = audit_pyproject(root)
            self.assertFalse(ok_p)
            joined_p = "\n".join(errs_p)
            self.assertIn("[build-system].requires", joined_p)
            self.assertIn("dependency-groups [dev]", joined_p)

            (root / ".github" / "workflows").mkdir(parents=True)
            (root / ".github" / "workflows" / "leak.yml").write_text(
                "name: leak\nenv:\n  HOME_DIR: C:\\Users\\alice\\private\n",
                encoding="utf-8",
            )
            ok_s, errs_s, _ = audit_source_tree(root)
            self.assertFalse(ok_s)
            self.assertTrue(any(".github/workflows/leak.yml" in e for e in errs_s), errs_s)

    def test_classify_dist_rejects_blank_or_lying_gpl_dist_info(self) -> None:
        from guards.spdx_audit import _classify_dist

        class _FakeMeta(dict):
            def get_all(self, key: str):
                return self.get(key, [])

        class _FakeDist:
            def __init__(self, root: Path, meta: dict[str, object], lic_text: str):
                self._root = root
                self.metadata = _FakeMeta(meta)
                self.version = "1.0.0"
                lic_p = root / "demo-1.0.0.dist-info" / "LICENSE"
                lic_p.parent.mkdir(parents=True, exist_ok=True)
                lic_p.write_text(lic_text, encoding="utf-8")
                self.files = ["demo-1.0.0.dist-info/LICENSE"]

            def locate_file(self, rel: str) -> Path:
                return self._root / rel

        gpl_only = (
            "GNU GENERAL PUBLIC LICENSE Version 3. Everyone is permitted to copy "
            "and distribute verbatim copies, with no warranty disclaimer."
        )
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            # Case 1: Blank metadata + GPLv3 dist-info LICENSE -> FAIL
            res_blank = _classify_dist(_FakeDist(r / "c1", {"Name": "sneaky-gpl"}, gpl_only))
            self.assertEqual(res_blank["status"], "FAIL")

            # Case 2: Lying 'MIT' metadata header + pure GPLv3 dist-info LICENSE -> FAIL
            res_lying = _classify_dist(
                _FakeDist(r / "c2", {"Name": "lying-gpl", "License-Expression": "MIT"}, gpl_only)
            )
            self.assertEqual(res_lying["status"], "FAIL")

            # Case 3: Genuine MIT metadata + MIT LICENSE with third-party FreeType FTL/GPL notice -> PASS
            mit_plus_ftl = "MIT License\nPermission is hereby granted, free of charge...\n" + gpl_only
            res_ok = _classify_dist(
                _FakeDist(r / "c3", {"Name": "clean-mit", "License-Expression": "MIT"}, mit_plus_ftl)
            )
            self.assertEqual(res_ok["status"], "PASS")

    def test_g0_spdx_dataset_firewall_allows_clean_lanes_and_blocks_mutants(self) -> None:
        from guards.spdx_audit import (
            SPDX_TIER_CC0,
            SPDX_TIER_CC_BY_4,
            SPDX_TIER_HARD_BLOCKED,
            SPDX_TIER_PERMISSIVE,
            SPDX_TIER_SPDX_NULL,
            classify_spdx_policy,
            validate_dataset_provenance_entry,
        )

        # Positive controls across all 4 permitted lanes
        ok_cc0, errs_cc0, t_cc0 = validate_dataset_provenance_entry(
            {
                "dataset_id": "nist-shalm-2015",
                "spdx": "17 U.S.C. § 105",
                "source_ref": "https://s3.amazonaws.com/nist-belltestdata/belldata/",
                "target_surface": "physproof_cc0",
                "raw_bytes_in_target": 0,
                "zero_bundled_raw_data": True,
            }
        )
        self.assertTrue(ok_cc0, errs_cc0)
        self.assertEqual(t_cc0, SPDX_TIER_CC0)

        ok_ccby, errs_ccby, t_ccby = validate_dataset_provenance_entry(
            {
                "dataset_id": "zenodo-20768087-ibm-qpu",
                "spdx": "CC-BY-4.0",
                "source_ref": "https://zenodo.org/api/records/20768087",
                "target_surface": "forge_runtime",
                "raw_bytes_in_target": 0,
                "attribution_json_present": True,
                "checksum": "a" * 64,
            }
        )
        self.assertTrue(ok_ccby, errs_ccby)
        self.assertEqual(t_ccby, SPDX_TIER_CC_BY_4)

        ok_null, errs_null, t_null = validate_dataset_provenance_entry(
            {
                "dataset_id": "pantheonplus-shoes",
                "spdx": None,
                "source_ref": "https://github.com/PantheonPlusSH0ES/DataRelease",
                "target_surface": "ephemeral_tmp",
                "storage_path": "/tmp/exp-c4-pantheon",
                "wiped_on_exit": True,
            }
        )
        self.assertTrue(ok_null, errs_null)
        self.assertEqual(t_null, SPDX_TIER_SPDX_NULL)

        ok_mit, errs_mit, t_mit = validate_dataset_provenance_entry(
            {
                "dataset_id": "union3-v1.0.1",
                "spdx": "MIT",
                "source_ref": "https://zenodo.org/records/15825522",
                "target_surface": "forge_runtime",
                "raw_bytes_in_target": 0,
            }
        )
        self.assertTrue(ok_mit, errs_mit)
        self.assertEqual(t_mit, SPDX_TIER_PERMISSIVE)

        # Planted negative-control mutants: hard-blocked NC-ND, GPLv3, 4TU, InC-NC
        for mutant in (
            {
                "dataset_id": "zenodo-11399276",
                "spdx": "CC-BY-NC-ND-4.0",
                "source_ref": "https://zenodo.org/records/11399276",
                "target_surface": "ephemeral_tmp",
                "storage_path": "/tmp/x",
                "wiped_on_exit": True,
            },
            {
                "dataset_id": "cosmopower-jax",
                "spdx": "GPL-3.0",
                "source_ref": "https://pypi.org/project/cosmopower-jax/",
                "target_surface": "forge_runtime",
            },
            {
                "dataset_id": "4tu-bell",
                "spdx": "InC-NC",
                "source_ref": "https://data.4tu.nl/articles/123",
                "target_surface": "ephemeral_tmp",
                "storage_path": "/tmp/y",
                "wiped_on_exit": True,
            },
            # Lying metadata mutant: claims MIT/CC0-1.0 while pointing at Zenodo 11399276 or 4tu.nl!
            {
                "dataset_id": "sneaky-alias-nc-nd",
                "spdx": "MIT",
                "source_ref": "https://zenodo.org/records/11399276",
                "target_surface": "forge_runtime",
            },
            {
                "dataset_id": "sneaky-alias-4tu",
                "spdx": "CC0-1.0",
                "source_ref": "https://data.4tu.nl/articles/999999",
                "target_surface": "physproof_cc0",
                "raw_bytes_in_target": 0,
                "zero_bundled_raw_data": True,
            },
        ):
            ok_m, errs_m, t_m = validate_dataset_provenance_entry(mutant)
            self.assertFalse(ok_m)
            self.assertEqual(t_m, SPDX_TIER_HARD_BLOCKED)
            self.assertTrue(any("hard_blocked_license_or_dataset" in e for e in errs_m), errs_m)

        # Planted mutant: CC-BY-4.0 leaking onto CC0 PhysProof or public R2
        for bad_surface in ("physproof_cc0", "r2_public"):
            ok_leak, errs_leak, _ = validate_dataset_provenance_entry(
                {
                    "dataset_id": "desi-dr1-dr2-bao",
                    "spdx": "CC-BY-4.0",
                    "source_ref": "https://data.desi.lbl.gov/public/dr1/LICENSE.md",
                    "target_surface": bad_surface,
                    "attribution_json_present": True,
                    "checksum": "b" * 64,
                }
            )
            self.assertFalse(ok_leak)
            self.assertTrue(any("non_cc0_zero_byte_violation" in e for e in errs_leak), errs_leak)

        # Planted mutant: spdx=null (DES-SN5YR / DR6-ACT-lite / bao_data) outside /tmp or unwiped
        ok_sn, errs_sn, _ = validate_dataset_provenance_entry(
            {
                "dataset_id": "des-sn5yr",
                "spdx": "spdx=null",
                "source_ref": "https://github.com/des-science/DES-SN5YR",
                "target_surface": "r2_public",
                "storage_path": "/var/data/sn5yr",
                "wiped_on_exit": False,
            }
        )
        self.assertFalse(ok_sn)
        self.assertTrue(any("spdx_null_surface_violation" in e for e in errs_sn), errs_sn)
        self.assertTrue(any("spdx_null_path_violation" in e for e in errs_sn), errs_sn)
        self.assertTrue(any("spdx_null_wipe_violation" in e for e in errs_sn), errs_sn)

        # Unknown/unrecognized license fails closed to HARD_BLOCKED
        self.assertEqual(classify_spdx_policy("Proprietary-Custom-1.0"), SPDX_TIER_HARD_BLOCKED)

    def test_lying_cc0_laundering_of_known_cc_by_4_or_mit_dataset_rejected(self) -> None:
        from guards.spdx_audit import (
            SPDX_TIER_CC_BY_4,
            SPDX_TIER_PERMISSIVE,
            validate_dataset_provenance_entry,
        )

        # Exact repro from GW0 audit: known CC-BY-4.0 dataset declared as CC0-1.0 on physproof_cc0
        ok_ccby, errs_ccby, t_ccby = validate_dataset_provenance_entry(
            {
                "dataset_id": "zenodo-20768087-ibm-qpu",
                "spdx": "CC0-1.0",
                "source_ref": "https://zenodo.org/api/records/20768087",
                "target_surface": "physproof_cc0",
                "raw_bytes_in_target": 0,
                "zero_bundled_raw_data": True,
            }
        )
        self.assertFalse(ok_ccby)
        self.assertEqual(t_ccby, SPDX_TIER_CC_BY_4)
        self.assertTrue(any("non_cc0_zero_byte_violation" in e for e in errs_ccby), errs_ccby)
        self.assertTrue(any("spdx_tier_laundering_mismatch" in e for e in errs_ccby), errs_ccby)

        # Unknown alias pointing at a known CC-BY-4.0 Zenodo archive URL cannot launder as CC0-1.0
        ok_alias, errs_alias, t_alias = validate_dataset_provenance_entry(
            {
                "dataset_id": "renamed-qpu-shots",
                "spdx": "CC0-1.0",
                "source_ref": "https://zenodo.org/records/20768087",
                "target_surface": "r2_public",
                "raw_bytes_in_target": 0,
            }
        )
        self.assertFalse(ok_alias)
        self.assertEqual(t_alias, SPDX_TIER_CC_BY_4)
        self.assertTrue(any("non_cc0_zero_byte_violation" in e for e in errs_alias), errs_alias)

        # Known MIT dataset declared as CC0-1.0 fails closed even with 0 raw bytes
        ok_mit, errs_mit, t_mit = validate_dataset_provenance_entry(
            {
                "dataset_id": "union3-v1.0.1",
                "spdx": "CC0-1.0",
                "source_ref": "https://zenodo.org/records/15825522",
                "target_surface": "physproof_cc0",
                "raw_bytes_in_target": 0,
                "zero_bundled_raw_data": True,
            }
        )
        self.assertFalse(ok_mit)
        self.assertEqual(t_mit, SPDX_TIER_PERMISSIVE)
        self.assertTrue(any("spdx_tier_laundering_mismatch" in e for e in errs_mit), errs_mit)

    def test_zero_byte_surface_scanner_kills_planted_license_archive_and_pii_mutants(self) -> None:
        from guards.spdx_audit import audit_zero_byte_surface

        with tempfile.TemporaryDirectory() as td:
            clean_dir = Path(td) / "clean_cc0"
            clean_dir.mkdir()
            (clean_dir / "Summary.lean").write_text(
                "/-! Clean CC0-1.0 summary with zero raw bytes and zero PII. -/\n"
                "def count : Nat := 11892\n",
                encoding="utf-8",
            )
            ok_clean, errs_clean, summ_clean = audit_zero_byte_surface(
                clean_dir, surface="physproof_cc0"
            )
            self.assertTrue(ok_clean, errs_clean)
            self.assertEqual(summ_clean["files_scanned"], 1)

            # Planted mutants: CC-BY-4.0 text, NC-ND Zenodo 11399276, raw .hdf5, spdx=null repo, PII & hostname
            bad_dir = Path(td) / "tainted_cc0"
            bad_dir.mkdir()
            (bad_dir / "raw_leak.hdf5").write_bytes(b"\x89HDF\r\n\x1a\n")
            (bad_dir / "license_leak.txt").write_text(
                "License: CC-BY-4.0\n"
                "Mirror: https://zenodo.org/records/11399276\n"
                "Dataset: PantheonPlusSH0ES\n"
                "Contact: researcher@gmail.com\n"
                "Path: C:\\Users\\alice\\secrets\n"
                "Host: workstation-01.local\n",
                encoding="utf-8",
            )
            ok_bad, errs_bad, _ = audit_zero_byte_surface(
                bad_dir,
                surface="physproof_cc0",
                extra_pii_terms=["ExampleRedactedSurname"],
            )
            self.assertFalse(ok_bad)
            joined = "\n".join(errs_bad)
            self.assertIn("bundled_raw_archive_forbidden", joined)
            self.assertIn("non_cc0_cc_by_4_forbidden", joined)
            self.assertIn("hard_blocked_spdx", joined)
            self.assertIn("spdx_null_outside_tmp", joined)
            self.assertIn("personal_email", joined)
            self.assertIn("windows_home_path", joined)
            self.assertIn("local_hostname_detected", joined)

            # Planted extra PII term (e.g. caller-supplied surname redaction)
            pii_dir = Path(td) / "pii_only"
            pii_dir.mkdir()
            (pii_dir / "note.md").write_text("Author: ExampleRedactedSurname\n", encoding="utf-8")
            ok_pii, errs_pii, _ = audit_zero_byte_surface(
                pii_dir,
                surface="r2_public",
                extra_pii_terms=["ExampleRedactedSurname"],
            )
            self.assertFalse(ok_pii)
            self.assertTrue(any("redacted_term_detected" in e for e in errs_pii), errs_pii)

    def test_cc_by_4_code_header_and_arxiv_2612_15100_anc_cell_probe_rejected(self) -> None:
        from guards.spdx_audit import audit_zero_byte_surface

        with tempfile.TemporaryDirectory() as td:
            # 1. Clean-room MIT python + CC0-1.0 Lean file pass cleanly
            clean = Path(td) / "clean_repo"
            (clean / "PhysProof").mkdir(parents=True)
            (clean / "guards").mkdir(parents=True)
            (clean / "PhysProof" / "CleanCellProbe.lean").write_text(
                "import Init\n"
                "/-! Clean Cell Probe — Original CC0-1.0 clean-room kernel. -/\n"
                "theorem clean_ok : True := trivial\n",
                encoding="utf-8",
            )
            (clean / "guards" / "helper.py").write_text(
                '"""Clean MIT helper module."""\nVALUE = 1\n',
                encoding="utf-8",
            )
            ok_clean, errs_clean, summ_clean = audit_source_tree(clean)
            self.assertTrue(ok_clean, errs_clean)
            self.assertEqual(summ_clean["lean_files_scanned"], 1)

            # 2. Planted CC-BY-4.0 code headers & arXiv:2612.15100 anc/ imports fail closed
            tainted = Path(td) / "tainted_repo"
            (tainted / "PhysProof").mkdir(parents=True)
            (tainted / "wave2").mkdir(parents=True)
            (tainted / "PhysProof" / "TaintedCellProbe.lean").write_text(
                "/- SPDX-License-Identifier: CC-BY-4.0 -/\n"
                "import CslibFrontier.Computability.CellProbe\n"
                "def tag : String := \"cell_probe_membership_cslib_frontier\"\n",
                encoding="utf-8",
            )
            (tainted / "wave2" / "tainted_py.py").write_text(
                "# SPDX-License-Identifier: CC-BY-4.0\n"
                'REF = "CslibFrontier.Computability.CellProbe"\n',
                encoding="utf-8",
            )
            (tainted / "lakefile.toml").write_text(
                'name = "bad"\n'
                'git = "https://github.com/cslib-community/cslib-frontier"\n',
                encoding="utf-8",
            )
            ok_bad, errs_bad, _ = audit_source_tree(tainted)
            self.assertFalse(ok_bad)
            joined = "\n".join(errs_bad)
            self.assertIn("banned_cc_by_4_lean_header", joined)
            self.assertIn("banned_arxiv_2612_15100_anc_cell_probe", joined)
            self.assertIn("banned_cc_by_4_code_header", joined)
            self.assertIn("banned_cslib_frontier_cell_probe_manifest", joined)

            # 3. Zero-byte surface scanner also rejects CC-BY-4.0 code header & anc/ imports on forge_runtime
            ok_surf, errs_surf, _ = audit_zero_byte_surface(tainted, surface="forge_runtime")
            self.assertFalse(ok_surf)
            joined_surf = "\n".join(errs_surf)
            self.assertIn("banned_cc_by_4_code_header", joined_surf)
            self.assertIn("banned_arxiv_2612_15100_anc_cell_probe", joined_surf)

    def test_claude_worktrees_skipped_across_source_and_surface_walks(self) -> None:
        from guards.spdx_audit import audit_zero_byte_surface

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "wave2").mkdir()
            (root / "PhysProof").mkdir()
            (root / "wave2" / "clean.py").write_text("VALUE = 42\n", encoding="utf-8")
            (root / "PhysProof" / "Clean.lean").write_text(
                "import Init\ntheorem ok : True := trivial\n",
                encoding="utf-8",
            )
            (root / "pyproject.toml").write_text(
                '[project]\nname = "clean"\ndependencies = []\n',
                encoding="utf-8",
            )

            # Nested .claude/worktrees/ checkout with self-copy patterns, .lean, manifest, and archive
            wt = root / ".claude" / "worktrees" / "exp-branch"
            (wt / "guards").mkdir(parents=True)
            (wt / "PhysProof").mkdir(parents=True)
            (wt / "guards" / "spdx_audit.py").write_text(
                "import autoeft\nx = jax.pure_callback(f, y)\nurl = 'https://data.4tu.nl/x'\n",
                encoding="utf-8",
            )
            (wt / "PhysProof" / "Tainted.lean").write_text(
                "/- SPDX-License-Identifier: CC-BY-4.0 -/\n"
                "import CslibFrontier.Computability.CellProbe\n",
                encoding="utf-8",
            )
            (wt / "lakefile.toml").write_text(
                'name = "bad"\ngit = "https://github.com/h5i-dev/NoCompiler"\n',
                encoding="utf-8",
            )
            (wt / "dump.hdf5").write_bytes(b"\x89HDF\r\n\x1a\n")

            ok_src, errs_src, summ_src = audit_source_tree(root)
            self.assertTrue(ok_src, errs_src)
            self.assertEqual(summ_src["python_files_scanned"], 1)
            self.assertEqual(summ_src["lean_files_scanned"], 1)
            self.assertEqual(summ_src["manifests_scanned"], 1)

            ok_surf, errs_surf, summ_surf = audit_zero_byte_surface(root, surface="physproof_cc0")
            self.assertTrue(ok_surf, errs_surf)
            self.assertEqual(summ_surf["files_scanned"], 3)

    def test_non_claude_sibling_dir_still_enforced_fail_closed(self) -> None:
        from guards.spdx_audit import audit_zero_byte_surface

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".claude_unignored").mkdir()
            (root / ".claude_unignored" / "bad.py").write_text(
                "import autoeft\nurl = 'https://data.4tu.nl/articles/1'\n",
                encoding="utf-8",
            )
            (root / ".claude_unignored" / "Bad.lean").write_text(
                "/- SPDX-License-Identifier: CC-BY-4.0 -/\n",
                encoding="utf-8",
            )
            (root / ".claude_unignored" / "lakefile.toml").write_text(
                'name = "bad"\ngit = "https://github.com/h5i-dev/NoCompiler"\n',
                encoding="utf-8",
            )

            ok_src, errs_src, _ = audit_source_tree(root)
            self.assertFalse(ok_src)
            joined_src = "\n".join(errs_src)
            self.assertIn("forbidden_import_autoeft", joined_src)
            self.assertIn("banned_cc_by_4_lean_header", joined_src)
            self.assertIn("banned_nocompiler_manifest", joined_src)

            ok_surf, errs_surf, _ = audit_zero_byte_surface(root, surface="physproof_cc0")
            self.assertFalse(ok_surf)
            joined_surf = "\n".join(errs_surf)
            self.assertIn("hard_blocked_spdx", joined_surf)
            self.assertIn("non_cc0_cc_by_4_forbidden", joined_surf)


if __name__ == "__main__":
    unittest.main()
