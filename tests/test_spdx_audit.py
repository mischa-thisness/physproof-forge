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


if __name__ == "__main__":
    unittest.main()
