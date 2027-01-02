#!/usr/bin/env python3
"""Unit tests for Round 9 SWING Q4.11 pendulum trainer and watch-line emitter.

Core tests run in bare Python >=3.10 standard library (zero third-party packages).
Optional NumPy-backed tests (finite-difference gradient verification and `--smoke`
end-to-end execution) skip cleanly if NumPy is absent.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import control.r9_swing.train_pendulum as tp

try:
    import numpy as _NP
except ImportError:
    _NP = None


def _make_random_mirror_layers(dims: tuple[int, int, int, int], seed: int) -> list[dict[str, object]]:
    """Build exact int16 mirror-paired Q4.11 layers using bare stdlib RNG."""
    rng = random.Random(seed)
    h1, h2 = dims[1], dims[2]
    p1, p2 = h1 // 2, h2 // 2
    w1_e = [[rng.randint(-4096, 4096) for _ in range(3)] for _ in range(p1)]
    b1_e = [rng.randint(-2048, 2048) for _ in range(p1)]
    w2_e = [[rng.randint(-2048, 2048) for _ in range(h1)] for _ in range(p2)]
    b2_e = [rng.randint(-2048, 2048) for _ in range(p2)]
    w3_lo = [[rng.randint(-2048, 2048) for _ in range(h2)] for _ in range(4)]
    b3_lo = [rng.randint(-2048, 2048) for _ in range(4)]
    w3_mid = [rng.randint(-2048, 2048) for _ in range(p2)]
    b3_mid = rng.randint(-2048, 2048)
    return tp.expand_mirror_layers_int(w1_e, b1_e, w2_e, b2_e, w3_lo, b3_lo, w3_mid, b3_mid)


class TestBareStdlibCore(unittest.TestCase):
    """Tests that MUST pass with strictly zero third-party packages installed."""

    def test_lazy_imports_no_top_level_numpy_or_torch(self) -> None:
        """Importing control.r9_swing.train_pendulum must succeed even if numpy/torch are blocked."""
        code = (
            "import builtins, sys\n"
            "real_import = builtins.__import__\n"
            "def blocked(name, *a, **kw):\n"
            "    if name.split('.')[0] in ('numpy', 'torch'):\n"
            "        raise ImportError(f'blocked {name}')\n"
            "    return real_import(name, *a, **kw)\n"
            "builtins.__import__ = blocked\n"
            "import control.r9_swing.train_pendulum as m\n"
            "assert m.KERNEL_AUTHORITY == 0\n"
            "assert m.ARCH_SPECS['mlp_64x64_sym'].weight_count == 5001\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")

    def test_architecture_weight_counts_and_budget(self) -> None:
        expected = {
            "mlp_64x64_sym": ((3, 64, 64, 9), True, 5001, 2501),
            "mlp_64x64_free": ((3, 64, 64, 9), False, 5001, 5001),
            "mlp_48x48_sym": ((3, 48, 48, 9), True, 2985, 1493),
            "mlp_32x32_sym": ((3, 32, 32, 9), True, 1481, 741),
        }
        self.assertEqual(set(tp.ARCH_SPECS.keys()), set(expected.keys()))
        for name, (dims, mir, w_tot, w_uniq) in expected.items():
            spec = tp.ARCH_SPECS[name]
            self.assertEqual(spec.dims, dims)
            self.assertEqual(spec.mirror_symmetric, mir)
            self.assertEqual(spec.weight_count, w_tot)
            self.assertEqual(tp.mlp_weight_count(dims), w_tot)
            self.assertEqual(spec.unique_weight_count, w_uniq)
            self.assertEqual(tp.mlp_unique_weight_count(dims, mir), w_uniq)
            self.assertLessEqual(spec.weight_count, tp.S1_MAX_WEIGHTS)
        self.assertEqual(tp.FIXED_SEEDS, (101, 202, 303, 404, 505))

    def test_canonical_trig_table_strict_and_mirror_symmetric(self) -> None:
        sin_q, cos_q = tp.build_canonical_trig_table(1600, 11)
        self.assertEqual(len(sin_q), 1600)
        self.assertEqual(len(cos_q), 1600)
        ok, errs = tp.verify_trig_table_strict(sin_q, cos_q, 1600, 11, require_mirror=True)
        self.assertTrue(ok, msg=f"trig table errors: {errs}")
        # Negative control: perturbing entry 800 by +1 LSB must fail strict check
        bad_sin = list(sin_q)
        bad_sin[800] += 1
        bad_ok, _ = tp.verify_trig_table_strict(bad_sin, cos_q, 1600, 11, require_mirror=False)
        self.assertFalse(bad_ok)

    def test_exact_mirror_symmetry_500_random_inputs(self) -> None:
        """Verify exact integer eval_q411(-s, c, -w)[8-k] == eval_q411(s, c, w)[k] on 500 inputs."""
        for arch_name in ("mlp_64x64_sym", "mlp_48x48_sym", "mlp_32x32_sym"):
            spec = tp.ARCH_SPECS[arch_name]
            layers = _make_random_mirror_layers(spec.dims, seed=hash(arch_name) & 0xFFFF)
            ok, errs = tp.verify_mirror_paired_weights(layers, spec.dims)
            self.assertTrue(ok, msg=f"{arch_name} pairing errors: {errs}")

            net = {
                "q_shift": tp.Q_SHIFT,
                "tie_break": "smallest_index",
                "mirror_symmetric": True,
                "dims": list(spec.dims),
                "layers": layers,
            }
            rng = random.Random(20270102)
            # Include exact symmetry axis points (0, -2048, 0) and (0, +2048, 0) plus 500 random triples
            test_inputs = [(0, -2048, 0), (0, 2048, 0), (2048, 0, 2049), (-2048, 0, -2049)]
            test_inputs.extend(
                (rng.randint(-2048, 2048), rng.randint(-2048, 2048), rng.randint(-2049, 2049))
                for _ in range(500)
            )
            for s_q, c_q, w_q in test_inputs:
                y_pos = tp.eval_q411_logits(net, s_q, c_q, w_q)
                y_neg = tp.eval_q411_logits(net, -s_q, c_q, -w_q)
                self.assertEqual(y_neg, list(reversed(y_pos)))

            # Also test exact mirror symmetry of strict box IBP on hanging-still box
            m_pos = tp.eval_q411_box_ibp_allowed_mask(net, -16, 16, -2048, -2040, -10, 10, strict_mirror=True)
            self.assertGreater(m_pos, 0)
            for k in range(9):
                self.assertEqual(bool(m_pos & (1 << k)), bool(m_pos & (1 << (8 - k))))

            # Tampering a single weight breaks mirror verification
            layers_bad = json.loads(json.dumps(layers))
            layers_bad[0]["W"][1][0] += 1
            mir_ok, _ = tp.verify_mirror_paired_weights(layers_bad, spec.dims)
            self.assertFalse(mir_ok)

    def test_artifact_schema_roundtrip_and_atomic_write(self) -> None:
        spec = tp.ARCH_SPECS["mlp_32x32_sym"]
        layers = _make_random_mirror_layers(spec.dims, seed=101)
        sin_q, cos_q = tp.build_canonical_trig_table(1600, 11)
        art = tp.build_pendulum_v1_artifact(
            arch=spec.name,
            seed=101,
            steps=6000,
            dims=spec.dims,
            mirror_symmetric=spec.mirror_symmetric,
            layers=layers,
            sin_q=sin_q,
            cos_q=cos_q,
            plan_commit=tp.PLAN_COMMIT_FULL,
        )
        ok, errs = tp.verify_pendulum_v1_artifact(art, check_trig=True)
        self.assertTrue(ok, msg=f"artifact errors: {errs}")
        for key in ("schema", "model", "trig_table", "network", "arch", "seed", "plan_commit", "steps", "sha256"):
            self.assertIn(key, art)
        self.assertEqual(art["schema"], "r9-swing-pendulum-v1")
        self.assertEqual(art["weight_count"], 1481)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "nested" / "mlp_32x32_sym_seed101.json"
            digest = tp.atomic_write_json(out_file, art)
            self.assertEqual(len(digest), 64)
            # Confirm no leftover temporary files in parent dir
            siblings = [p.name for p in out_file.parent.iterdir()]
            self.assertEqual(siblings, ["mlp_32x32_sym_seed101.json"])

            loaded = tp.load_json_strict(out_file)
            self.assertEqual(loaded, art)
            ok2, errs2 = tp.verify_pendulum_v1_artifact(loaded, check_trig=True)
            self.assertTrue(ok2, msg=f"round-trip errors: {errs2}")

            # Tampering a single weight must fail sha256 verification
            tampered = json.loads(json.dumps(loaded))
            tampered["network"]["layers"][2]["b"][0] += 1
            ok_bad, bad_errs = tp.verify_pendulum_v1_artifact(tampered, check_trig=False)
            self.assertFalse(ok_bad)
            self.assertTrue(any("sha256" in e for e in bad_errs))

        # Check Checker A spec conversion preserves exact weights and trig table
        spec_a = tp.to_checker_a_spec(art, n_theta=800, n_omega=480)
        self.assertEqual(spec_a["schema"], "r9-swing-pendulum-v1")
        self.assertEqual(spec_a["controller"]["kind"], "q411_mlp")
        self.assertEqual(spec_a["controller"]["dims"], list(spec.dims))
        self.assertEqual(len(spec_a["sin_table"]), 1600)

    def test_watch_lines_compliance_and_size_cap(self) -> None:
        """Verify tick, state (64-pt path, 32x48 map, 32-pt curves + rivals), and end lines."""
        buf = io.StringIO()
        now_t = [1798900000.0]
        watch = tp.SwingWatch(
            run="swing-train-01",
            plan=tp.PLAN_COMMIT_SHORT,
            out=buf,
            clock=lambda: now_t[0],
            tick_interval=15.0,
            state_interval=60.0,
        )

        # Build realistic 64-pt trajectory from quantized network and 32x48 map
        spec = tp.ARCH_SPECS["mlp_32x32_sym"]
        layers = _make_random_mirror_layers(spec.dims, seed=202)
        net = {
            "q_shift": tp.Q_SHIFT,
            "tie_break": "smallest_index",
            "mirror_symmetric": True,
            "dims": list(spec.dims),
            "layers": layers,
        }
        sin_q, cos_q = tp.build_canonical_trig_table(1600, 11)
        path = tp.simulate_pendulum_path_q411(net, sin_q, cos_q, points=64)
        self.assertEqual(len(path), 64)
        self.assertAlmostEqual(path[0][0], 0.0, places=2)
        self.assertAlmostEqual(path[-1][0], 12.6, places=2)
        self.assertTrue(all(len(pt) == 4 and all(math.isfinite(x) for x in pt) for pt in path))

        # Synthetic 96x64 boolean grid -> 32 rows x 48-bit ints (all max bits set for worst-case size)
        full_grid = [[True for _ in range(64)] for _ in range(96)]
        map_rows = tp.encode_quick_map_rows(full_grid, rows=32, cols=48)
        self.assertEqual(len(map_rows), 32)
        self.assertTrue(all(r == [(1 << 48) - 1] for r in map_rows))

        curve_sim = [[round(i * 0.5, 2), round(50.0 + i * 1.4, 1)] for i in range(40)]
        curve_sure = [[round(i * 0.5, 2), round(20.0 + i * 2.1, 1)] for i in range(40)]

        rivals = {
            "rival_table": 93.5,
            "rival_hand": 79.0,
            "rival_tree": 82.4,
            "rival_small_table": 74.1,
        }

        sent_tick = watch.tick(
            "mlp_64x64_sym seed 101",
            1000,
            6000,
            num={
                "minutes": 0.5,
                "sim_pct": 88.2,
                "sure_pct": 45.1,
                "weights": 5001,
                "seed": 101,
                "cells": 96000,
                "start_box": "not yet",
                **rivals,
            },
            force=True,
        )
        self.assertTrue(sent_tick)

        now_t[0] += 65.0
        sent_state = watch.state(
            "mlp_64x64_sym seed 101",
            3000,
            6000,
            num={
                "minutes": 1.6,
                "sim_pct": 94.4,
                "sure_pct": 87.3,
                "weights": 5001,
                "seed": 101,
                "cells": 96000,
                "start_box": "covered (sampled)",
                **rivals,
            },
            series={
                "path": path,
                "map": map_rows,
                "curve_sim": curve_sim,
                "curve_sure": curve_sure,
            },
            note="quick check mlp_64x64_sym seed 101 step 3000",
            now=True,
        )
        self.assertTrue(sent_state)

        now_t[0] += 20.0
        sent_end = watch.end(
            "done",
            part="train end",
            done=6000,
            of=6000,
            num={"minutes": 2.0, "weights": 5001, "seed": 101},
            note="finished mlp_64x64_sym seed 101",
        )
        self.assertTrue(sent_end)
        self.assertEqual(watch.left_out, 0)

        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)
        kinds: list[str] = []
        for ln in lines:
            self.assertLessEqual(len(ln), tp.WATCH_MAX_LINE)
            parsed = tp.watch_parse(ln)
            self.assertIsNotNone(parsed, msg=f"failed to parse line: {ln[:200]}")
            assert parsed is not None
            job, kind, payload = parsed
            self.assertEqual(job, "swing")
            self.assertEqual(payload["plan"], tp.PLAN_COMMIT_SHORT)
            kinds.append(kind)
            if kind == "state":
                self.assertEqual(len(payload["series"]["path"]), 64)
                self.assertEqual(len(payload["series"]["map"]), 32)
                self.assertLessEqual(len(payload["series"]["curve_sim"]), 32)
                self.assertLessEqual(len(payload["series"]["curve_sure"]), 32)
        self.assertEqual(kinds, ["tick", "state", "end"])

        # Negative control: banned words & slashes must be rejected by watch_problems
        bad_payload = {
            "v": 1,
            "run": "swing-train-01",
            "n": 1,
            "t": 1798900000,
            "plan": tp.PLAN_COMMIT_SHORT,
            "part": "seed 1/5 passed",
            "done": 1,
            "of": 5,
        }
        self.assertTrue(len(tp.watch_problems("swing", "tick", bad_payload)) > 0)

    def test_load_rivals_json_flat_and_nested(self) -> None:
        """load_rivals_json must parse both flat maps and nested rivals_summary.json objects."""
        self.assertEqual(tp.load_rivals_json(None), {})
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            flat_path = root / "rivals_watch.json"
            flat_path.write_text(
                json.dumps(
                    {
                        "rival_table": 94.15,
                        "rival_hand": 81.64,
                        "rival_tree": 84.2,
                        "rival_small_table": 90.01,
                        "ignored_key": 12.3,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                tp.load_rivals_json(flat_path),
                {
                    "rival_table": 94.15,
                    "rival_hand": 81.64,
                    "rival_tree": 84.2,
                    "rival_small_table": 90.01,
                },
            )

            nested_path = root / "rivals_summary.json"
            nested_path.write_text(
                json.dumps(
                    {
                        "rival_table": {"good_pct": 94.1484, "start_all_good": True},
                        "rival_hand": {"good_pct": 81.641},
                        "rival_tree": {"good_pct": 84.199},
                        "rival_small_table": {"good_pct": 90.012},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                tp.load_rivals_json(nested_path),
                {
                    "rival_table": 94.15,
                    "rival_hand": 81.64,
                    "rival_tree": 84.2,
                    "rival_small_table": 90.01,
                },
            )

    def test_exact_grid_regions_800x480_counts(self) -> None:
        """Exact Plan §2.4 rational region masks match locked (800, 480) counts."""
        goal_in, goal_hit, stay_out, start_cells = tp._exact_grid_regions(800, 480)
        self.assertEqual(len(start_cells), 140)
        self.assertEqual(len(goal_hit), 1200)
        self.assertGreater(len(goal_in), 0)
        self.assertLessEqual(len(goal_in), len(goal_hit))
        self.assertGreater(len(stay_out), len(goal_hit))


@unittest.skipIf(_NP is None, "NumPy not installed; skipping NumPy training tests")
class TestNumpyTrainingAndSmoke(unittest.TestCase):
    """NumPy-backed tests for exact analytical gradients, IBP symmetry, and --smoke."""

    def test_analytical_gradients_match_finite_differences(self) -> None:
        """Verify CE + IBP margin analytical gradients (both sym and free) against central diffs."""
        np = _NP
        assert np is not None
        rng = np.random.default_rng(7)
        bsz = 12
        x_c = rng.uniform(-0.8, 0.8, size=(bsz, 3)).astype(np.float32)
        x_r = rng.uniform(0.01, 0.04, size=(bsz, 3)).astype(np.float32)
        q_raw = rng.uniform(0.1, 1.0, size=(bsz, 9)).astype(np.float32)
        q_prob = q_raw / q_raw.sum(axis=1, keepdims=True)
        g_mask = np.zeros((bsz, 9), dtype=bool)
        for i in range(bsz):
            g_mask[i, i % 9] = True
            if i % 3 == 0:
                g_mask[i, 8 - (i % 9)] = True
        has_ibp = np.ones((bsz,), dtype=bool)
        sample_w = rng.uniform(0.5, 2.0, size=(bsz,)).astype(np.float32)

        for arch_name in ("mlp_32x32_sym", "mlp_64x64_free"):
            spec = tp.ARCH_SPECS[arch_name]
            # Use compact dimensions via a temporary ArchSpec for fast full finite-diff check
            small_spec = tp.ArchSpec(
                name=f"tiny_{arch_name}",
                dims=(3, 6, 6, 9),
                mirror_symmetric=spec.mirror_symmetric,
                weight_count=tp.mlp_weight_count((3, 6, 6, 9)),
                unique_weight_count=tp.mlp_unique_weight_count((3, 6, 6, 9), spec.mirror_symmetric),
            )
            params = tp._init_params(np, small_spec, np.random.default_rng(42))
            _, grads, _ = tp._forward_and_grad(
                np,
                params,
                small_spec,
                x_c,
                x_r,
                q_prob,
                g_mask,
                has_ibp,
                sample_w,
                ibp_weight=0.6,
                ibp_margin=2.5,
                quantize_ste=False,
            )

            eps = 1e-3
            checked = 0
            for p_idx, (p_arr, g_arr) in enumerate(zip(params, grads)):
                flat_p = p_arr.ravel()
                flat_g = g_arr.ravel()
                # Sample up to 6 entries per tensor
                step_i = max(1, len(flat_p) // 6)
                for k in range(0, len(flat_p), step_i):
                    orig = float(flat_p[k])
                    flat_p[k] = np.float32(orig + eps)
                    l_plus, _, _ = tp._forward_and_grad(
                        np, params, small_spec, x_c, x_r, q_prob, g_mask, has_ibp, sample_w,
                        ibp_weight=0.6, ibp_margin=2.5, quantize_ste=False,
                    )
                    flat_p[k] = np.float32(orig - eps)
                    l_minus, _, _ = tp._forward_and_grad(
                        np, params, small_spec, x_c, x_r, q_prob, g_mask, has_ibp, sample_w,
                        ibp_weight=0.6, ibp_margin=2.5, quantize_ste=False,
                    )
                    flat_p[k] = np.float32(orig)
                    num_g = (l_plus - l_minus) / (2.0 * eps)
                    ana_g = float(flat_g[k])
                    scale = max(1.0, abs(num_g), abs(ana_g))
                    self.assertLess(
                        abs(num_g - ana_g) / scale,
                        2e-2,
                        msg=f"{arch_name} param[{p_idx}][{k}]: num={num_g} ana={ana_g}",
                    )
                    checked += 1
            self.assertGreater(checked, 20)

    def test_analytical_gradients_with_active_row_l1_cap(self) -> None:
        """Verify soft row-L1 excess cap gradients match central finite differences (sym & free)."""
        np = _NP
        assert np is not None
        rng = np.random.default_rng(19)
        bsz = 8
        x_c = rng.uniform(-0.7, 0.7, size=(bsz, 3)).astype(np.float32)
        x_r = rng.uniform(0.01, 0.03, size=(bsz, 3)).astype(np.float32)
        q_prob = np.zeros((bsz, 9), dtype=np.float32)
        g_mask = np.zeros((bsz, 9), dtype=bool)
        for i in range(bsz):
            k_act = 0 if (i % 2 == 0) else 8
            q_prob[i, k_act] = 1.0
            g_mask[i, k_act] = True
        has_ibp = np.ones((bsz,), dtype=bool)
        sample_w = np.ones((bsz,), dtype=np.float32)

        for mir in (True, False):
            small_spec = tp.ArchSpec(
                name=f"tiny_l1_{mir}",
                dims=(3, 6, 6, 9),
                mirror_symmetric=mir,
                weight_count=tp.mlp_weight_count((3, 6, 6, 9)),
                unique_weight_count=tp.mlp_unique_weight_count((3, 6, 6, 9), mir),
            )
            params = [p * np.float32(5.0) for p in tp._init_params(np, small_spec, np.random.default_rng(77))]
            _, grads, stats = tp._forward_and_grad(
                np, params, small_spec, x_c, x_r, q_prob, g_mask, has_ibp, sample_w,
                ibp_weight=0.25, ibp_margin=0.5, quantize_ste=False, l1_reg=2.0e-3,
            )
            self.assertGreater(stats["loss_l1"], 0.0)
            eps = 1e-3
            for p_idx, (p_arr, g_arr) in enumerate(zip(params, grads)):
                flat_p = p_arr.ravel()
                flat_g = g_arr.ravel()
                for k in range(0, len(flat_p), max(1, len(flat_p) // 4)):
                    orig = float(flat_p[k])
                    flat_p[k] = np.float32(orig + eps)
                    l_plus, _, _ = tp._forward_and_grad(
                        np, params, small_spec, x_c, x_r, q_prob, g_mask, has_ibp, sample_w,
                        ibp_weight=0.25, ibp_margin=0.5, quantize_ste=False, l1_reg=2.0e-3,
                    )
                    flat_p[k] = np.float32(orig - eps)
                    l_minus, _, _ = tp._forward_and_grad(
                        np, params, small_spec, x_c, x_r, q_prob, g_mask, has_ibp, sample_w,
                        ibp_weight=0.25, ibp_margin=0.5, quantize_ste=False, l1_reg=2.0e-3,
                    )
                    flat_p[k] = np.float32(orig)
                    num_g = (l_plus - l_minus) / (2.0 * eps)
                    ana_g = float(flat_g[k])
                    scale = max(1.0, abs(num_g), abs(ana_g))
                    self.assertLess(
                        abs(num_g - ana_g) / scale,
                        2e-2,
                        msg=f"mir={mir} param[{p_idx}][{k}]: num={num_g} ana={ana_g}",
                    )

    def test_q30_grid_and_sensor_boxes_mirror_symmetry(self) -> None:
        """Exact Q30 transition grid and sensor boxes must satisfy exact mirror pairing."""
        np = _NP
        assert np is not None
        sin_q, cos_q = tp.build_canonical_trig_table(1600, 11)
        nt, nw = 40, 24
        grid = tp._build_q30_grid(np, nt, nw, 1, 200)
        self.assertTrue(np.array_equal(grid["oob"], grid["oob"][::-1, ::-1, ::-1]))
        self.assertTrue(np.array_equal(grid["stay_box_ok"], grid["stay_box_ok"][::-1, ::-1, ::-1]))
        x_lo, x_hi = tp._exact_sensor_boxes_grid(np, nt, nw, sin_q, cos_q)
        x_lo_2d = x_lo.reshape(nt, nw, 3)
        x_hi_2d = x_hi.reshape(nt, nw, 3)
        self.assertTrue(np.allclose(x_lo_2d[:, :, 0], -x_hi_2d[::-1, ::-1, 0]))
        self.assertTrue(np.allclose(x_lo_2d[:, :, 1], x_lo_2d[::-1, ::-1, 1]))
        self.assertTrue(np.allclose(x_lo_2d[:, :, 2], -x_hi_2d[::-1, ::-1, 2]))

    def test_ibp_loss_zero_penalty_on_symmetric_start_tie(self) -> None:
        """On StartCells with G(c) = {0, 8}, mirror tie y_0 == y_8 must incur zero self-penalty."""
        np = _NP
        assert np is not None
        spec = tp.ARCH_SPECS["mlp_32x32_sym"]
        params = tp._init_params(np, spec, np.random.default_rng(101))
        # Set output biases so k=0 and k=8 strictly dominate k=1..7 by +5.0 everywhere
        for i in range(len(params)):
            params[i] = np.zeros_like(params[i])
        params[5][0] = 5.0  # b3_lo[0] -> sets BOTH b3[0] = 5.0 and b3[8] = 5.0!

        x_c = np.array([[0.0, -1.0, 0.0]], dtype=np.float32)
        x_r = np.array([[0.01, 0.01, 0.01]], dtype=np.float32)
        q_prob = np.array([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]], dtype=np.float32)
        g_mask = np.array([[True, False, False, False, False, False, False, False, True]], dtype=bool)
        has_ibp = np.array([True], dtype=bool)
        sample_w = np.array([1.0], dtype=np.float32)

        _, _, stats = tp._forward_and_grad(
            np, params, spec, x_c, x_r, q_prob, g_mask, has_ibp, sample_w,
            ibp_weight=1.0, ibp_margin=1.0, quantize_ste=False,
        )
        self.assertEqual(stats["loss_ibp"], 0.0)

    def test_smoke_cli_end_to_end(self) -> None:
        """Run `--smoke` end-to-end, verifying atomic JSON, mirror symmetry, and valid watch lines."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "smoke_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "control.r9_swing.train_pendulum",
                    "--smoke",
                    "--out-dir",
                    str(out_dir),
                    "--run-id",
                    "swing-train-99",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")

            watch_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("[WATCH|")]
            self.assertGreaterEqual(len(watch_lines), 3)
            kinds = []
            for ln in watch_lines:
                self.assertLessEqual(len(ln), tp.WATCH_MAX_LINE)
                parsed = tp.watch_parse(ln)
                self.assertIsNotNone(parsed, msg=f"invalid watch line: {ln[:200]}")
                assert parsed is not None
                self.assertEqual(parsed[0], "swing")
                kinds.append(parsed[1])
            self.assertIn("tick", kinds)
            self.assertIn("state", kinds)
            self.assertEqual(kinds[-1], "end")

            art_file = out_dir / "mlp_32x32_sym_seed101_smoke.json"
            self.assertTrue(art_file.is_file())
            art = tp.load_json_strict(art_file)
            ok, errs = tp.verify_pendulum_v1_artifact(art, check_trig=True)
            self.assertTrue(ok, msg=f"smoke artifact invalid: {errs}")
            self.assertTrue(art["network"]["mirror_symmetric"])
            self.assertEqual(art["weight_count"], 1481)

            # Spot-check exact integer mirror symmetry on the trained quantized network
            net = art["network"]
            for s_q, c_q, w_q in ((0, -2048, 0), (123, -1900, 456), (-1500, 1200, 777)):
                y_a = tp.eval_q411_logits(net, s_q, c_q, w_q)
                y_b = tp.eval_q411_logits(net, -s_q, c_q, -w_q)
                self.assertEqual(y_b, list(reversed(y_a)))

    def test_hard_cell_reweight_and_mini_live_suite(self) -> None:
        """Exercise hard-cell emphasis rounds, rivals-json, and run_live_suite summary atomicity."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            rivals_file = root / "rivals.json"
            rivals_file.write_text(
                json.dumps(
                    {
                        "rival_table": 93.5,
                        "rival_hand": 79.0,
                        "rival_tree": 82.1,
                        "rival_small_table": 74.0,
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "suite"
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                summary = tp.run_live_suite(
                    archs=("mlp_32x32_sym",),
                    seeds=(101, 202),
                    steps=15,  # triggers hard_rounds = {5, 10}
                    batch_size=128,
                    out_dir=out_dir,
                    run_id="swing-train-98",
                    rivals_path=rivals_file,
                    enable_watch=True,
                    dp_n_theta=40,
                    dp_n_omega=24,
                )
            emitted = [ln for ln in captured.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(emitted), summary["watch_lines_emitted"])
            for ln in emitted:
                self.assertLessEqual(len(ln), tp.WATCH_MAX_LINE)
                self.assertIsNotNone(tp.watch_parse(ln), msg=f"bad suite line: {ln[:200]}")
            self.assertEqual(summary["status"], "done")
            self.assertEqual(summary["watch_lines_dropped"], 0)
            self.assertGreaterEqual(summary["watch_lines_emitted"], 4)
            self.assertEqual(len(summary["runs"]), 2)
            for rec in summary["runs"]:
                self.assertEqual(rec["status"], "completed")
                art_path = out_dir / rec["file"]
                self.assertTrue(art_path.is_file())
                art = tp.load_json_strict(art_path)
                ok, errs = tp.verify_pendulum_v1_artifact(art, check_trig=True)
                self.assertTrue(ok, msg=f"suite artifact errors: {errs}")
            self.assertTrue((out_dir / "suite_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
