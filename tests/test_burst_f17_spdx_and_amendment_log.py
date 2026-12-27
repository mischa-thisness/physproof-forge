"""Licence firewall and amendment critic: spellings, files and logs that used to slip through."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from guards import spdx_audit
from guards.spdx_audit import (
    SPDX_TIER_HARD_BLOCKED,
    _classify_dist,
    audit_source_tree,
    audit_zero_byte_surface,
    classify_spdx_policy,
)
from guards.spec_amendment_critic import append_amendment_log, validate_spec_amendment, verify_amendment_log
from tests.test_spec_amendment_critic import _valid_proposal


class _Meta(dict):
    def get_all(self, key: str) -> list[str]:
        return self.get(key, [])


class _Dist:
    version = "1.0"

    def __init__(self, licence: str, *files: str) -> None:
        self.metadata = _Meta({"Name": "demo", "License": licence})
        self.files = files

    def locate_file(self, rel: str) -> Path:
        return Path(rel)


def _audit(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        rc = spdx_audit.main(list(argv))
    return rc, out.getvalue()


class TestLicenceFirewall(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name: str, text: str) -> None:
        (self.root / name).write_text(text, encoding="utf-8")

    def test_copyleft_spelled_with_v(self) -> None:
        for name in ("LGPLv3", "LGPLv2.1", "LGPLv3+", "AGPLv3", "LGPL-3.0", "GPLv3"):
            with self.subTest(name):
                self.write("a.py", f"# License: {name}\n")
                self.write("A.lean", f"-- License: {name}\n")
                self.write("Cargo.toml", f'license = "{name}"\n')
                errs = "\n".join(audit_source_tree(self.root)[1])
                for where in ("a.py:1:", "A.lean:1:", "Cargo.toml:1:"):
                    self.assertIn(where, errs)
                self.assertEqual(_classify_dist(_Dist(f"MIT and {name}"))["status"], "FAIL")
                self.assertEqual(classify_spdx_policy(name), SPDX_TIER_HARD_BLOCKED)
        self.assertEqual(_classify_dist(_Dist("MIT"))["status"], "PASS")

    def test_banned_executables_without_extension_and_versioned_libraries(self) -> None:
        for name in ("form", "tform", "sage", "class", "nocompiler", "tform.exe"):
            res = _classify_dist(_Dist("MIT", f"../../../bin/{name}"))
            self.assertEqual((res["status"], res["binary_count"]), ("FAIL", 1), name)
        res = _classify_dist(_Dist("MIT", "demo/libx.so.5", "demo/liby.so.1.2.3", "demo/z.dylib", "demo/forms.py"))
        self.assertEqual((res["status"], res["binary_count"]), ("PASS", 3))

    def surface_reports_hostname(self, name: str, text: str) -> bool:
        self.write(name, text)
        errs = audit_zero_byte_surface(self.root, surface="forge_runtime")[1]
        (self.root / name).unlink()
        return any("local_hostname_detected" in e for e in errs)

    def test_attributes_are_not_hostnames(self) -> None:
        for name, text in (
            ("a.py", "import threading\nstate = threading.local()\ncfg.local = cfg.internal\n"),
            ("a.js", "self.local = this.internal;\nctx.local(1);\n"),
            ("A.lean", "theorem t (S : D) (v : S.Internal) : v = v := rfl\n"),
            ("a.md", "Each thread has its own `threading.local()`.\n"),
        ):
            self.assertFalse(self.surface_reports_hostname(name, text), name)

    def test_hostnames_are_still_found(self) -> None:
        for name, text in (
            ("a.py", "HOST = 'workstation-01.local'\n"),
            ("a.py", "x = 1  # built on nas.lan\n"),
            ("a.py", "this is not Python: ( workstation-01.local\n"),
            ("a.js", "fetch('http://db.internal/x');\n"),
            ("A.lean", "-- built on workstation-01.local\n"),
            ("a.txt", "workstation-01.local(desk)\n"),
        ):
            self.assertTrue(self.surface_reports_hostname(name, text), text)

    def test_a_scan_of_nothing_does_not_pass(self) -> None:
        for argv in (
            ("--repo", str(self.root), "--check-source"),
            ("--repo", str(self.root / "typo"), "--check-source"),
            ("--check-surface", str(self.root)),
        ):
            rc, out = _audit(*argv)
            self.assertEqual(rc, 1, out)
            self.assertIn("refusing no-op pass", out)

    def test_bundled_data_audit_runs_without_check_installed(self) -> None:
        self.write("a.py", "x = 1\n")
        argv = ("--repo", str(self.root), "--check-source", "--audit-bundled-data")
        flavio = {"flavio_yaml": {"yaml_file_count": 3}, "pdg_sqlite": {"installed": False}}
        absent = {"flavio_yaml": {"installed": False}, "pdg_sqlite": {"installed": False}}
        for result, rc_wanted, text in (
            ((True, [], flavio), 0, "flavio_yml=3"),
            ((False, ["bad marker"], flavio), 1, "[bundled_data] bad marker"),
            ((True, [], absent), 1, "no bundled data to audit"),
        ):
            with mock.patch.object(spdx_audit, "audit_bundled_data", return_value=result):
                rc, out = _audit(*argv)
            self.assertEqual(rc, rc_wanted, out)
            self.assertIn(text, out)


class TestAmendmentCritic(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "amendments.jsonl"

    def test_text_that_looks_like_a_key_marker_is_still_checked(self) -> None:
        leak = "prover transcript: tactic state at C:\\Users\\alice\\x"
        for prefix in ("", "__KEY__:"):
            evidence = {"kind": "code_grounded_witness", "artifact_ref": "X-1", "summary": prefix + leak}
            res = validate_spec_amendment(_valid_proposal(necessity_evidence=evidence))
            self.assertEqual(res["verdict"], "REJECTED", prefix)
            self.assertEqual(
                res["violations"],
                [
                    "proof_blindness_violation_text: necessity_evidence.summary",
                    "pii_or_local_path_leak: necessity_evidence.summary",
                ],
            )

    def test_unicode_line_separators_do_not_split_an_entry(self) -> None:
        for n, sep in enumerate("\u2028\u2029\u0085", start=1):
            append_amendment_log(self.log, _valid_proposal(amendment_id=f"AMD{sep}{n}"))
        rep = verify_amendment_log(self.log)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["entries"], 3)

    def test_emptied_and_shortened_logs(self) -> None:
        for n in range(3):
            append_amendment_log(self.log, _valid_proposal(amendment_id=f"AMD-{n}"))
        lines = self.log.read_text(encoding="utf-8").splitlines(keepends=True)
        tip = verify_amendment_log(self.log)["chain_tip"]
        self.assertEqual(tip, json.loads(lines[-1])["entry_sha256"])

        append_amendment_log(self.log, _valid_proposal(amendment_id="AMD-later"))
        self.assertTrue(verify_amendment_log(self.log, known_tip=tip)["ok"])

        self.log.write_text("".join(lines[:2]), encoding="utf-8")
        self.assertFalse(verify_amendment_log(self.log)["known_tip_checked"])
        rep = verify_amendment_log(self.log, known_tip=tip)
        self.assertFalse(rep["ok"])
        self.assertIn("known_tip_missing", rep["violations"][0])

        self.log.write_text("", encoding="utf-8")
        self.assertEqual(verify_amendment_log(self.log)["violations"], ["empty_log"])


if __name__ == "__main__":
    unittest.main()
