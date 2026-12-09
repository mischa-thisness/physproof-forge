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


if __name__ == "__main__":
    unittest.main()
