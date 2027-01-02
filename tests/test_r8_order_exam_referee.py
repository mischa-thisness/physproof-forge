#!/usr/bin/env python3
"""Unit tests for Round 8 ORDER-7 Blind Sealed-Exam Referee (`campaigns/r8_order_exam_referee.py`).

Runs cleanly under bare Python >= 3.10 stdlib (zero numpy/torch required) as well as venv.
Covers:
  - Pure-stdlib top-level imports, zero PII / zero local paths, fixed pre-registered seeds.
  - Fail-closed cryptographic verification (manifest, 27 checkpoints, 11 Stage-2 JSONs,
    4 ORDER-4 files, 3 sealed exam files, and canonical bundle_sha256): positive + 4 negative
    tamper tests.
  - Exact class-balanced macro-error (18 spacetime + 13 fake), unweighted 31-family macro-error,
    and Amendment #6 worst fake-family FPR + Wilson CI.
  - Exact two-level class-stratified paired bootstrap and §5.2/§5.3 O1 grading (PASS /
    INCONCLUSIVE / FAIL / INVALID).
  - Exact dimension-balanced O3 macro-MAE bootstrap and §5.2 + Amendment #5 O2/O3/O4 grading.
  - Programmatic Markdown receipt rendering with zero unmatched decimal numbers (numcheck parity).
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest

from campaigns import r8_order_exam_referee as ref

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_and_meta(path: Path, data: bytes) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _build_synthetic_frozen_tree(tmp: Path) -> dict[str, object]:
    """Create a complete minimal valid tree matching verify_freeze_and_exam_integrity schema."""
    s2_dir = tmp / "order-s2"
    o4_dir = tmp / "order-4"
    ex_dir = tmp / "exam"

    # 27 checkpoints (9 each across 3 groups)
    ckpts: dict[str, dict[str, object]] = {"spacetime_o1": {}, "curvature_o2": {}, "dim_o3": {}}
    for grp in ckpts:
        for i in range(9):
            rel = f"{grp}/m{i}.pt"
            ckpts[grp][rel] = _write_and_meta(s2_dir / rel, f"ckpt:{grp}:{i}".encode())

    # dim/order2_o3_dim.json
    o3_dim_bytes = b'{"models":{}}'
    o3_dim_meta = _write_and_meta(s2_dir / "dim/order2_o3_dim.json", o3_dim_bytes)
    dim_sum_bytes = json.dumps(
        {
            "order2_o3_json_filename": "order2_o3_dim.json",
            "order2_o3_json_sha256": o3_dim_meta["sha256"],
        }
    ).encode()

    # 10 Stage-2 JSON artifacts
    s2_artifacts: dict[str, object] = {}
    s2_names = [
        "dim/dim_summary.json",
        "o2_flat_null_4000.json",
        "o5_joint_shuffled_and_leak_controls.json",
        "o5_old_twin_negative_control.json",
        "o5_verification.json",
        "order2_o2.json",
        "order2_spacetime.json",
        "order3_o1_head_to_head.json",
        "order3_o2_head_to_head_m500.json",
        "r8_order_stage2_local_raw.json",
    ]
    for rel in s2_names:
        payload = dim_sum_bytes if rel == "dim/dim_summary.json" else f'{{"name":"{rel}"}}'.encode()
        s2_artifacts[rel] = _write_and_meta(s2_dir / rel, payload)

    # 4 ORDER-4 files (for negative/positive tests, we test against custom constants via monkeypatch)
    o4_artifacts: dict[str, object] = {}
    for rel in (
        "o4_short_rule_plan44_intervals.json",
        "o4_short_rule_strict_k5.json",
        "order4_top_certified_fakes_adjs.npz",
        "r8_order_4_raw.json",
    ):
        o4_artifacts[rel] = _write_and_meta(o4_dir / rel, f"o4:{rel}".encode())

    # 3 sealed exam files
    sealed_files = []
    for fn, role in (
        ("r8_order_exam_worlds.py", "sealed_exam_worlds"),
        ("trap4_twin_generators.py", "trap4_twin_generators"),
        ("test_r8_order_exam_worlds.py", "sealed_exam_verification_suite"),
    ):
        m = _write_and_meta(ex_dir / fn, f"# {fn}\n".encode())
        sealed_files.append({"filename": fn, "sha256": m["sha256"], "byte_size": m["bytes"], "role": role})
    bundle_sha = ref.compute_exam_bundle_sha256(sealed_files)

    exam_seal_path = tmp / "exam_seal.json"
    exam_seal_path.write_text(
        json.dumps({"sealed_files": sealed_files, "bundle_sha256": bundle_sha}, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "order3_checkpoints": ckpts,
        "order2_baseline_artifacts": s2_artifacts,
        "order4_frozen_rules_and_receipt": o4_artifacts,
        "sealed_exam_expected_sha256": {
            "bundle_sha256": bundle_sha,
            "r8_order_exam_worlds.py": sealed_files[0]["sha256"],
            "trap4_twin_generators.py": sealed_files[1]["sha256"],
        },
        "o5_pre_exam_status": {"passed": True},
    }
    manifest_path = tmp / "manifest.json"
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    return {
        "manifest_path": manifest_path,
        "manifest_sha": manifest_sha,
        "exam_seal_path": exam_seal_path,
        "models_s2_dir": s2_dir,
        "models_o4_dir": o4_dir,
        "exam_dir": ex_dir,
        "bundle_sha": bundle_sha,
        "o3_dim_sha": o3_dim_meta["sha256"],
        "sealed_files": sealed_files,
        "o4_artifacts": o4_artifacts,
    }


class TestExamRefereeHygieneAndLocks(unittest.TestCase):
    def test_pure_stdlib_top_level_and_zero_local_paths(self) -> None:
        src_path = REPO_ROOT / "campaigns" / "r8_order_exam_referee.py"
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        banned_top = {"numpy", "torch", "scipy", "sklearn", "pandas"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], banned_top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], banned_top)

        self.assertNotIn("/home/", src)
        self.assertNotIn("/Users/", src)
        self.assertEqual(ref.KERNEL_AUTHORITY, 0)
        self.assertEqual(ref.EPISTEMIC_CODE, "computed_not_proved")
        self.assertEqual(ref.EXAM_BOOTSTRAP_SEED, 20270199)
        self.assertEqual(ref.EXAM_BOOTSTRAP_B, 10_000)

    def test_verify_freeze_and_exam_integrity_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctx = _build_synthetic_frozen_tree(Path(td))
            sf = ctx["sealed_files"]
            o4a = ctx["o4_artifacts"]

            # Patch module expected constants to synthetic fixture hashes for isolated test
            orig = (
                ref.EXPECTED_EXAM_WORLD_SHA256,
                ref.EXPECTED_TRAP4_TWIN_SHA256,
                ref.EXPECTED_EXAM_TEST_SHA256,
                ref.EXPECTED_O4_STRICT_RULE_SHA256,
                ref.EXPECTED_O4_PLAN44_RULE_SHA256,
            )
            try:
                ref.EXPECTED_EXAM_WORLD_SHA256 = sf[0]["sha256"]
                ref.EXPECTED_TRAP4_TWIN_SHA256 = sf[1]["sha256"]
                ref.EXPECTED_EXAM_TEST_SHA256 = sf[2]["sha256"]
                ref.EXPECTED_O4_STRICT_RULE_SHA256 = o4a["o4_short_rule_strict_k5.json"]["sha256"]
                ref.EXPECTED_O4_PLAN44_RULE_SHA256 = o4a["o4_short_rule_plan44_intervals.json"]["sha256"]

                # Positive pass
                res = ref.verify_freeze_and_exam_integrity(
                    manifest_path=ctx["manifest_path"],
                    exam_seal_path=ctx["exam_seal_path"],
                    models_s2_dir=ctx["models_s2_dir"],
                    models_o4_dir=ctx["models_o4_dir"],
                    exam_dir=ctx["exam_dir"],
                    expected_manifest_sha256=ctx["manifest_sha"],
                    expected_exam_bundle_sha256=ctx["bundle_sha"],
                    expected_order2_o3_dim_sha256=ctx["o3_dim_sha"],
                )
                self.assertTrue(res["all_verified"])
                self.assertEqual(res["verified_counts"]["order3_checkpoints"], 27)
                self.assertEqual(res["verified_counts"]["stage2_jsons"], 11)
                self.assertEqual(res["verified_counts"]["order4_artifacts"], 4)
                self.assertEqual(res["verified_counts"]["sealed_exam_files"], 3)

                # Negative 1: wrong manifest hash
                with self.assertRaises(ref.ExamRefereeIntegrityError):
                    ref.verify_freeze_and_exam_integrity(
                        manifest_path=ctx["manifest_path"],
                        exam_seal_path=ctx["exam_seal_path"],
                        models_s2_dir=ctx["models_s2_dir"],
                        models_o4_dir=ctx["models_o4_dir"],
                        exam_dir=ctx["exam_dir"],
                        expected_manifest_sha256="0" * 64,
                        expected_exam_bundle_sha256=ctx["bundle_sha"],
                        expected_order2_o3_dim_sha256=ctx["o3_dim_sha"],
                    )

                # Negative 2: wrong bundle hash
                with self.assertRaises(ref.ExamRefereeIntegrityError):
                    ref.verify_freeze_and_exam_integrity(
                        manifest_path=ctx["manifest_path"],
                        exam_seal_path=ctx["exam_seal_path"],
                        models_s2_dir=ctx["models_s2_dir"],
                        models_o4_dir=ctx["models_o4_dir"],
                        exam_dir=ctx["exam_dir"],
                        expected_manifest_sha256=ctx["manifest_sha"],
                        expected_exam_bundle_sha256="f" * 64,
                        expected_order2_o3_dim_sha256=ctx["o3_dim_sha"],
                    )

                # Negative 3: tampered checkpoint byte
                ckpt_p = Path(ctx["models_s2_dir"]) / "spacetime_o1/m0.pt"
                orig_ckpt = ckpt_p.read_bytes()
                ckpt_p.write_bytes(orig_ckpt + b"X")
                with self.assertRaises(ref.ExamRefereeIntegrityError):
                    ref.verify_freeze_and_exam_integrity(
                        manifest_path=ctx["manifest_path"],
                        exam_seal_path=ctx["exam_seal_path"],
                        models_s2_dir=ctx["models_s2_dir"],
                        models_o4_dir=ctx["models_o4_dir"],
                        exam_dir=ctx["exam_dir"],
                        expected_manifest_sha256=ctx["manifest_sha"],
                        expected_exam_bundle_sha256=ctx["bundle_sha"],
                        expected_order2_o3_dim_sha256=ctx["o3_dim_sha"],
                    )
                ckpt_p.write_bytes(orig_ckpt)

                # Negative 4: tampered sealed exam file
                ex_p = Path(ctx["exam_dir"]) / "r8_order_exam_worlds.py"
                ex_p.write_bytes(b"# tampered\n")
                with self.assertRaises(ref.ExamRefereeIntegrityError):
                    ref.verify_freeze_and_exam_integrity(
                        manifest_path=ctx["manifest_path"],
                        exam_seal_path=ctx["exam_seal_path"],
                        models_s2_dir=ctx["models_s2_dir"],
                        models_o4_dir=ctx["models_o4_dir"],
                        exam_dir=ctx["exam_dir"],
                        expected_manifest_sha256=ctx["manifest_sha"],
                        expected_exam_bundle_sha256=ctx["bundle_sha"],
                        expected_order2_o3_dim_sha256=ctx["o3_dim_sha"],
                    )
            finally:
                (
                    ref.EXPECTED_EXAM_WORLD_SHA256,
                    ref.EXPECTED_TRAP4_TWIN_SHA256,
                    ref.EXPECTED_EXAM_TEST_SHA256,
                    ref.EXPECTED_O4_STRICT_RULE_SHA256,
                    ref.EXPECTED_O4_PLAN44_RULE_SHA256,
                ) = orig


class TestStatisticsBootstrapsAndGrading(unittest.TestCase):
    def test_o1_class_balanced_macro_error_and_worst_fake(self) -> None:
        space_fams = [f"sp_{i}" for i in range(18)]
        fake_fams = [f"fk_{i}" for i in range(13)]
        pf: dict[str, dict[str, object]] = {}
        for f in space_fams:
            pf[f] = {"label": 1, "n": 100, "n_errors": 10, "error_rate": 0.10}
        for i, f in enumerate(fake_fams):
            ne = 40 if i == 0 else 20
            pf[f] = {"label": 0, "n": 100, "n_errors": ne, "error_rate": ne / 100.0}

        agg = ref.compute_o1_macro_metrics(pf, space_families=space_fams, fake_families=fake_fams)
        exp_fk = (0.40 + 12 * 0.20) / 13.0
        exp_cb = 0.5 * (0.10 + exp_fk)
        exp_unw = (18 * 0.10 + 0.40 + 12 * 0.20) / 31.0
        self.assertAlmostEqual(agg["class_balanced_macro_error"], exp_cb, places=10)
        self.assertAlmostEqual(agg["unweighted_31_macro_error"], exp_unw, places=10)
        self.assertEqual(agg["worst_fake_family"], "fk_0")
        self.assertAlmostEqual(agg["worst_fake_fpr"], 0.40, places=10)
        self.assertLess(agg["worst_fake_fpr_wilson_ci95"][0], 0.40)
        self.assertGreater(agg["worst_fake_fpr_wilson_ci95"][1], 0.40)

    def test_paired_two_level_o1_bootstrap_and_grading(self) -> None:
        space_fams = [f"sp_{i}" for i in range(18)]
        fake_fams = [f"fk_{i}" for i in range(13)]
        err_net = {}
        err_sim = {}
        for f in space_fams:
            err_net[f] = [1.0] * 5 + [0.0] * 45   # 0.10
            err_sim[f] = [1.0] * 10 + [0.0] * 40  # 0.20
        for f in fake_fams:
            err_net[f] = [1.0] * 5 + [0.0] * 45   # 0.10
            err_sim[f] = [1.0] * 15 + [0.0] * 35  # 0.30

        res_py = ref.paired_two_level_o1_bootstrap(
            err_net, err_sim, space_fams, fake_fams, n_boot=300, seed=20270199, use_numpy=False
        )
        self.assertAlmostEqual(res_py["e_net"], 0.10, places=10)
        self.assertAlmostEqual(res_py["e_simple"], 0.25, places=10)
        self.assertAlmostEqual(res_py["ratio_e"], 0.40, places=10)
        self.assertLess(res_py["ratio_e_two_level_ci95"][1], 1.0)
        self.assertLess(res_py["delta_e_two_level_ci95"][1], 0.0)
        self.assertLessEqual(res_py["max_family_error_regression"], 0.0)

        g_pass = ref.grade_o1_verdict(
            e_net=res_py["e_net"],
            e_simple=res_py["e_simple"],
            ratio_ci95=res_py["ratio_e_two_level_ci95"],
            delta_ci95=res_py["delta_e_two_level_ci95"],
            max_family_regression=res_py["max_family_error_regression"],
            o5_passed=True,
        )
        self.assertEqual(g_pass["verdict"], "PASS")

        # Per-family > 3pp regression forces FAIL even when ratio <= 0.7
        g_reg = ref.grade_o1_verdict(
            e_net=0.10, e_simple=0.25, ratio_ci95=[0.30, 0.50], delta_ci95=[-0.20, -0.10],
            max_family_regression=0.05, o5_passed=True
        )
        self.assertEqual(g_reg["verdict"], "FAIL")

        # Point <= 0.7, no >3pp regression, CI spans 1.0 -> INCONCLUSIVE
        g_inc = ref.grade_o1_verdict(
            e_net=0.15, e_simple=0.25, ratio_ci95=[0.35, 1.05], delta_ci95=[-0.18, 0.02],
            max_family_regression=0.01, o5_passed=True
        )
        self.assertEqual(g_inc["verdict"], "INCONCLUSIVE")

        # O5 failed -> INVALID
        g_inv = ref.grade_o1_verdict(
            e_net=0.10, e_simple=0.25, ratio_ci95=[0.30, 0.50], delta_ci95=[-0.20, -0.10],
            max_family_regression=0.0, o5_passed=False
        )
        self.assertEqual(g_inv["verdict"], "INVALID")

    def test_o3_dim_balanced_bootstrap_and_amendment5_grading(self) -> None:
        cell_dims = {
            "c2a": 2, "c2b": 2,
            "c3a": 3, "c3b": 3,
            "c4a": 4, "c4b": 4, "c4c": 4,
            "c5a": 5, "c5b": 5, "c5c": 5,
        }
        abs_err = {
            "mm_raw": {c: [1.0] * 20 for c in cell_dims},
            "mm_clamped_2_5": {c: [0.8] * 20 for c in cell_dims},
            "constant_3_5": {c: [1.0] * 20 for c in cell_dims},
            "f2_only_tree": {c: [0.7] * 20 for c in cell_dims},
            "ridge_l2_0p01_35": {c: [0.30] * 20 for c in cell_dims},
            "mpnn_3seed_mean": {c: [0.20] * 20 for c in cell_dims},
            "motif_3seed_mean": {c: [0.40] * 20 for c in cell_dims},
        }
        boot = ref.paired_o3_macro_bootstrap(abs_err, cell_dims, n_boot=200, seed=20270199, use_numpy=False)
        self.assertAlmostEqual(boot["models"]["mpnn_3seed_mean"]["dim_balanced_macro_mae"], 0.20, places=10)
        self.assertAlmostEqual(boot["models"]["mpnn_3seed_mean"]["ratio_vs_mm_clamped"], 0.25, places=10)

        v_mpnn = ref.grade_o3_verdict(
            boot["models"]["mpnn_3seed_mean"],
            mae_mm_raw=1.0, mae_mm_clamped=0.8, mae_f2_reg=0.7, mae_constant_3_5=1.0,
            mae_val_best_simple=0.30, mae_exam_best_simple=0.30, o5_passed=True
        )
        self.assertEqual(v_mpnn["verdict"], "PASS")
        self.assertIn("adds signal", v_mpnn["amendment5_conclusion"])

        v_motif = ref.grade_o3_verdict(
            boot["models"]["motif_3seed_mean"],
            mae_mm_raw=1.0, mae_mm_clamped=0.8, mae_f2_reg=0.7, mae_constant_3_5=1.0,
            mae_val_best_simple=0.30, mae_exam_best_simple=0.30, o5_passed=True
        )
        self.assertEqual(v_motif["verdict"], "PASS")
        self.assertEqual(v_motif["amendment5_conclusion"], "counting small patterns is enough")

    def test_o2_and_o4_grading(self) -> None:
        v2 = ref.grade_o2_verdict(
            neural_acc_n1650_twin=0.87, neural_acc_n1650_1a=0.874,
            best_simple_acc_n1650_twin=0.905, best_simple_acc_n1650_1a=0.906, o5_passed=True
        )
        self.assertEqual(v2["verdict"], "FAIL")
        self.assertEqual(v2["amendment5_conclusion"], "counting small patterns is enough")

        v4 = ref.grade_o4_verdict(
            o1_verdict="PASS", retention_vs_motif=0.51, retention_vs_mpnn=0.62,
            survived_order4_adversarial=False, o5_passed=True
        )
        self.assertEqual(v4["verdict"], "FAIL")

    def test_committed_receipt_markdown_renders_with_zero_numcheck_mismatches(self) -> None:
        raw_p = REPO_ROOT / "campaigns" / "receipts" / "r8_order_exam_raw.json"
        md_p = REPO_ROOT / "docs" / "research" / "2027-01-01_r8_order_exam_receipt.md"
        if not raw_p.is_file() or not md_p.is_file():
            self.skipTest("Committed sealed-exam receipt artifacts not present")
        raw = json.loads(raw_p.read_text(encoding="utf-8"))
        rendered = ref.render_exam_receipt_markdown(raw)
        self.assertEqual(rendered, md_p.read_text(encoding="utf-8"))
        self.assertNotIn("/home/", rendered)
        self.assertNotIn("/Users/", rendered)
        self.assertNotIn("/home/", raw_p.read_text(encoding="utf-8"))

        # Exact numcheck.py decimal consistency check (pure stdlib)
        import bisect

        vals: list[float] = []

        def _walk(o: object) -> None:
            if isinstance(o, dict):
                for v in o.values():
                    _walk(v)
            elif isinstance(o, list):
                for v in o:
                    _walk(v)
            elif isinstance(o, bool):
                pass
            elif isinstance(o, (int, float)):
                vals.append(abs(float(o)))
            elif isinstance(o, str):
                for m in re.findall(r"\d+\.\d+(?:[eE][-+]?\d+)?", o):
                    vals.append(float(m))

        _walk(raw)
        vals = sorted(v for v in vals if v == v and v < 1e300)

        def _near(x: float, tol: float) -> bool:
            i = bisect.bisect_left(vals, x - tol)
            return i < len(vals) and vals[i] <= x + tol

        bad = 0
        for line in rendered.splitlines():
            clean = re.sub(r"arXiv:\S+|\d{4}-\d\d-\d\dT?\S*", "", line)
            for m in re.finditer(
                r"(?<![\w.])(\d+\.\d+)(?:(?:\s*(?:\\times|×)\s*10\^\{?(-?\d+)\}?)|[eE]([-+]?\d+))?(\s*\\?%)?",
                clean,
            ):
                s = m.group(1)
                digs = len(s.replace(".", "").lstrip("0"))
                dec = len(s.split(".")[1])
                if digs < 4:
                    continue
                e = int(m.group(2) or m.group(3) or 0)
                sc = 10.0 ** e
                x = float(s) * sc
                tol = 0.501 * (10.0 ** -dec) * sc
                if _near(x, tol) or _near(x / 100.0, tol / 100.0) or _near(x * 100.0, tol * 100.0):
                    continue
                bad += 1
        self.assertEqual(bad, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
