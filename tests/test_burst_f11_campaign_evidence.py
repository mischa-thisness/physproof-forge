"""Receipts and manifests say only what was measured, and the checks behind them can fail."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from campaigns import weakbsd_replay_runner as weakbsd
from campaigns import ym_lattice_gribov_campaign as ym
from control import alpha_crown_synth as alpha
from forge.nanoda_fastpath import KernelRefusal, NanodaFastPathError

BODY = b"x" * 123
FP64_HARDWARE = {"sku": "a100", "fp64_verified": True}
STEMS = ("ym_area_law_cic0", "ym_gribov_copy_cic0")


class _Response:
    def __init__(self, status: int, headers: dict[str, str]) -> None:
        self.status, self.headers = status, headers
        self._body = io.BytesIO(BODY)

    def read(self, n: int = -1) -> bytes:
        return self._body.read(n)

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestWeakBSDEvidence(unittest.TestCase):
    def _probe(self, status: int, headers: dict[str, str]) -> bool:
        return weakbsd.verify_gcs_v4_checkpoint_from_host(
            "https://example.invalid/x", expected_bytes=123, expected_sha256="0" * 64,
            full_sha256_roundtrip=False, urlopen_fn=lambda *a, **k: _Response(status, headers),
        )["ok"]

    def test_probe_accepts_only_the_exact_size(self) -> None:
        self.assertTrue(self._probe(206, {"Content-Range": "bytes 0-15/123"}))
        self.assertTrue(self._probe(200, {"Content-Length": "123"}))
        self.assertFalse(self._probe(206, {"Content-Range": "bytes 0-15/12345"}))
        self.assertFalse(self._probe(200, {"Content-Length": "12345"}))

    def _checkpoint(self, *, full: bool, size_on_server: int = 123) -> dict:
        vm = "CKPT_JSON:" + json.dumps({"ok": True, "bytes": 123, "sha256": hashlib.sha256(BODY).hexdigest()})
        real = weakbsd.verify_gcs_v4_checkpoint_from_host
        answer = _Response(200 if full else 206, {"Content-Range": f"bytes 0-15/{size_on_server}"})
        with mock.patch.object(weakbsd, "mint_gcs_v4_signed_url", lambda **k: "https://example.invalid/x"), \
                mock.patch.object(weakbsd, "colab_exec_python", lambda *a, **k: (0, vm, "")), \
                mock.patch.object(weakbsd, "verify_gcs_v4_checkpoint_from_host",
                                  lambda *a, **k: real(*a, **k, urlopen_fn=lambda *b, **c: answer)):
            return weakbsd.upload_and_verify_checkpoint(
                "exp-weakbsd-a", proj_dir="/p", bucket="bucket-x", run_id="run-0001", ckpt_idx=1, sa_json="{}",
                full_sha256_roundtrip=full,
            )

    def test_receipt_claims_a_hash_check_only_after_one(self) -> None:
        self.assertIs(self._checkpoint(full=True)["sha256_roundtrip_ok"], True)
        probed = self._checkpoint(full=False)
        self.assertEqual((probed["ok"], probed["sha256_roundtrip_ok"]), (True, None))
        self.assertFalse(self._checkpoint(full=False, size_on_server=12345)["ok"])

    def test_unreadable_mathlib_commit_is_refused(self) -> None:
        info = {"lakefile_b64": "", "head_sha": weakbsd.OPENAI_MATH_PINNED_SHA, "shim_smoke_rc": 0,
                "toolchain": weakbsd.PINNED_LEAN_TOOLCHAIN, "mathlib_sha": ""}
        for sha, accepted in ((weakbsd.UNPATCHED_MATHLIB_SHA_PREFIX + "0", True), ("", False)):
            out = "SETUP_JSON:" + json.dumps({**info, "mathlib_sha": sha})
            with self.subTest(sha), mock.patch.object(weakbsd, "colab_exec_python", lambda *a, **k: (0, out, "")), \
                    mock.patch.object(weakbsd, "assert_radcom_scoping_valid", lambda text: {"ok": True}):
                if accepted:
                    self.assertEqual(weakbsd.setup_weakbsd_vm("exp-weakbsd-a")["mathlib_sha"], sha)
                else:
                    with self.assertRaisesRegex(weakbsd.WeakBSDReplayError, "Mathlib SHA mismatch"):
                        weakbsd.setup_weakbsd_vm("exp-weakbsd-a")

    def test_stop_refuses_a_running_session_that_nobody_claimed(self) -> None:
        stops: list[str] = []

        def run(cmd, **kwargs):
            if "stop" in cmd:
                stops.append(cmd[-1])
            listing = "[exp-weakbsd-other] m-s-1 | Hardware: V5E1 |\n"
            return mock.Mock(returncode=0, stdout=listing, stderr="")

        argv = ["stop", "--session", "exp-weakbsd-other"]
        with mock.patch.object(weakbsd.subprocess, "run", run), mock.patch.object(weakbsd, "exit_on_sigterm"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual((weakbsd.main(argv), stops), (1, []))
            self.assertEqual((weakbsd.main([*argv, "--started-by-me"]), stops), (0, ["exp-weakbsd-other"]))


class TestYMManifest(unittest.TestCase):
    def _main(self, results: dict, *, treasury: str = "9000", verify=None, write: bool = True) -> dict:
        def build(_results, out_dir: Path) -> dict:
            out_dir.mkdir(exist_ok=True)
            for stem in STEMS if write else ():
                (out_dir / f"{stem}.bdag").write_bytes(bytes(100))
            return {"closures": {stem: {"axioms": []} for stem in STEMS}}

        def refuse(_data: bytes) -> None:
            refusal = KernelRefusal("rejected")
            refusal.rc = 7
            raise refusal

        with tempfile.TemporaryDirectory() as td, mock.patch.object(ym, "build_from_wave2_results", build), \
                mock.patch.object(ym, "verify_bdag_with_noetheron", verify or refuse), \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            (root / "in.json").write_text(json.dumps(results), encoding="utf-8")
            ym.main(["--results-json", str(root / "in.json"), "--closures-dir", str(root / "c"),
                     "--manifest-out", str(root / "out.json"), "--treasury-cu", treasury])
            return json.loads((root / "out.json").read_text(encoding="utf-8"))

    def test_unrecorded_results_are_null_in_the_manifest(self) -> None:
        m = ym.build_lab_ym_manifest({}, {})
        self.assertIs(m["compute"]["fp64_enabled"], False)
        self.assertIsNone(m["compute"]["precision"])
        self.assertIsNone(m["compute"]["accelerator"])
        for closure, mutant in zip(m["closures"].values(), m["tamper_mutants"]):
            self.assertEqual((closure["tamper_bdag_rc"], closure["zero_axioms"]), (None, None))
            self.assertEqual((mutant["bdag_rc"], mutant["rejected"]), (None, None))

    def test_main_records_what_the_kernel_answered(self) -> None:
        m = self._main({"hardware": FP64_HARDWARE})
        self.assertEqual(m["compute"]["precision"], "IEEE-754 FP64")
        self.assertEqual([(t["bdag_rc"], t["rejected"]) for t in m["tamper_mutants"]], [(7, True)] * 2)
        self.assertEqual([(c["tamper_bdag_rc"], c["zero_axioms"]) for c in m["closures"].values()], [(7, True)] * 2)

    def test_main_refuses_missing_evidence(self) -> None:
        def crash(_data: bytes) -> None:
            raise NanodaFastPathError("no answer")

        good = {"hardware": FP64_HARDWARE}
        cases = {
            "no hardware block": ({}, {}),
            "FP64 not recorded": ({"hardware": {"sku": "a100"}}, {}),
            "low treasury": (good, {"treasury": "3500.4"}),
            "unknown treasury": (good, {"treasury": "nan"}),
            "crash is no rejection": (good, {"verify": crash}),
            "missing .bdag": (good, {"write": False}),
        }
        for name, (results, options) in cases.items():
            with self.subTest(name), self.assertRaises(ym.YMCampaignGuardError):
                self._main(results, **options)


class TestAlphaNeuronWitness(unittest.TestCase):
    def test_wrong_relu_bounds_are_not_verified(self) -> None:
        box, mlp = alpha.build_demo_crossing_mlp()
        args = (box.x.radius(), box.v.radius(), mlp, alpha.Aff2Bounds.of_aff2(alpha.aff_x(box)),
                alpha.Aff2Bounds.of_aff2(alpha.aff_v(box)), [alpha.Q_SCALE // 2] * 6)
        _, witnesses = alpha.eval_mlp_alpha_bounds(*args)
        self.assertTrue(all(w.verified for w in witnesses))

        real = alpha.aff_relu_with_alpha

        def shifted(lo: int, hi: int):
            def fake(rx, rv, b, a):
                out = real(rx, rv, b, a)
                return alpha.Aff2Bounds(alpha.aff_add_const(out.lo, lo), alpha.aff_add_const(out.hi, hi))
            return fake

        for lo, hi in ((alpha.Q_SCALE, 0), (0, -alpha.Q_SCALE)):
            with self.subTest((lo, hi)), mock.patch.object(alpha, "aff_relu_with_alpha", shifted(lo, hi)):
                _, witnesses = alpha.eval_mlp_alpha_bounds(*args)
                self.assertFalse(all(w.verified for w in witnesses))


if __name__ == "__main__":
    unittest.main()
