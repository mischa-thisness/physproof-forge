"""Unit and smoke integration tests for Round 9 RING runner (`campaigns/r9_ring/run_ring.py`).

Passes under bare Python >= 3.10 standard library (`python3 -m unittest tests/test_r9_ring_runner.py -v`)
AND under environments with optional permissive packages (`numpy`, `scipy`, `h5py`, `gwsurrogate`).
Zero hardcoded local paths, zero PII, zero closed merger strain windows touched.
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from campaigns.r9_ring.catalog import FROZEN_CATALOG_27, get_event_by_name
from campaigns.r9_ring.noise import build_gwosc_dq_mask, psd_to_acf
from campaigns.r9_ring.run_ring import (
    CU_RATES_PER_HR,
    DEFAULT_OFFSOURCE_GUARD_S,
    ClosedBoxViolationError,
    RingRunnerWatch,
    _find_event_hdf5_files,
    build_arg_parser,
    build_synthetic_noise_pool,
    compute_colab_cu_estimates,
    extract_common_offsource_slices,
    load_gwosc_hdf5_offsource_pool,
    load_gwosc_hdf5_on_source_stretch,
    main as runner_main,
    psd_to_acf_fast,
    run_benchmark_cmd,
    run_rehearse_or_open_box,
    run_stage_calibration,
    spin_weighted_ylm_m2,
)
from campaigns.r9_ring.watch_bridge import RING_SAFE_MAX_LINE, parse as watch_parse, problems as watch_problems
from guards.pple_receipt import assert_zero_pii


def _make_valid_frozen_config(plan_commit: str = "16eb52c") -> dict:
    marks = {
        "R1": "GW150914 [0.90, 0.995] / [0.85, 0.995]",
        "R2": "255..285 / 300",
        "R3": "<= 26 / 300",
        "R4": "4/4 planted mistakes caught",
        "R5": "|d_med| <= 0.25 * W_90 on 5 loudest",
        "E1": ">= 180 / 200",
        "E2": ">= 274 / 300",
        "E3": "30..70 / 1000",
    }
    return {
        "plan_commit": plan_commit,
        "plan_timestamp_utc": "2027-01-01T00:00:00Z",
        "frozen_marks": marks,
        "actual_marks": dict(marks),
        "cut_m": 10.0,
        "n_tones": 1,
        "h1_joint_cal_stage2_passed": False,
        "gw250207_policy": "option_b_default_l1_v1",
    }


class TestRingRunnerCoreHelpers(unittest.TestCase):
    """Pure-stdlib & optional-NumPy unit tests for helpers, math identities, and fail-closed guards."""

    def test_spin_weighted_ylm_m2_exact_values(self) -> None:
        # At theta = 0: _{-2}Y_{2,2}(0, 0) = sqrt(5 / (4 pi)), _{-2}Y_{2,-2}(0, 0) = 0
        y22_0 = spin_weighted_ylm_m2(2, 2, 0.0, 0.0)
        y2m2_0 = spin_weighted_ylm_m2(2, -2, 0.0, 0.0)
        expected_22 = math.sqrt(5.0 / (4.0 * math.pi))
        self.assertAlmostEqual(y22_0.real, expected_22, places=12)
        self.assertAlmostEqual(y22_0.imag, 0.0, places=12)
        self.assertAlmostEqual(abs(y2m2_0), 0.0, places=12)
        # At theta = pi/2: |_{-2}Y_{2,2}(pi/2, 0)| = sqrt(5 / (64 pi))
        y22_eq = spin_weighted_ylm_m2(2, 2, 0.5 * math.pi, 0.0)
        self.assertAlmostEqual(abs(y22_eq), math.sqrt(5.0 / (64.0 * math.pi)), places=12)

    def test_psd_to_acf_fast_matches_noise_reference(self) -> None:
        fs = 256.0
        n_bins = 65
        psd = [1e-42 * (1.0 + 0.5 * math.cos(k * 0.2)) for k in range(n_bins)]
        acf_ref = psd_to_acf(psd, sample_rate_hz=fs, max_lag=32)
        acf_fast = psd_to_acf_fast(psd, sample_rate_hz=fs, max_lag=32, ridge_rel=0.0)
        self.assertEqual(len(acf_fast), 32)
        for a, b in zip(acf_ref, acf_fast):
            self.assertLess(abs(a - b) / abs(acf_ref[0]), 1e-12)

    def test_closed_box_guards_fail_closed(self) -> None:
        ev_closed = get_event_by_name("GW200224")
        ev_excl = get_event_by_name("GW200129")
        with self.assertRaises(ClosedBoxViolationError):
            load_gwosc_hdf5_offsource_pool(
                Path("nonexistent.hdf5"),
                detector="H1",
                t_merger_s=ev_closed.gps_merger_s,
                guard_s=16.0,  # Below strict 64 s off-source guard
            )
        with self.assertRaises(ClosedBoxViolationError):
            load_gwosc_hdf5_on_source_stretch(
                Path("nonexistent.hdf5"),
                event=ev_closed,
                detector="H1",
                allow_on_source=False,
            )
        with self.assertRaises(ClosedBoxViolationError):
            load_gwosc_hdf5_on_source_stretch(
                Path("nonexistent.hdf5"),
                event=ev_excl,
                detector="H1",
                allow_on_source=True,  # Excluded pre-opening GW200129 must STILL fail closed!
            )

    def test_common_offsource_slices_align_detectors(self) -> None:
        pools = build_synthetic_noise_pool(("H1", "L1"), sample_rate_hz=256.0, block_duration_s=64.0, seed=123)
        slices = extract_common_offsource_slices(pools, ("H1", "L1"), slice_index=3, duration_s=1.0)
        self.assertEqual(set(slices.keys()), {"H1", "L1"})
        self.assertAlmostEqual(slices["H1"][0], slices["L1"][0], places=9)
        self.assertEqual(len(slices["H1"][1]), 256)
        self.assertEqual(len(slices["L1"][1]), 256)

    def test_build_gwosc_dq_mask_enforces_both_dq_and_inj_masks(self) -> None:
        # 4 samples at 2 Hz = 2 seconds; second 1 has CBC_HW_INJ active (NO_CBC_HW_INJ bit = 0)
        samples = [1e-21, -1e-21, 2e-21, -2e-21]
        dq_names = ["DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3"]
        inj_names = ["NO_CBC_HW_INJ", "NO_BURST_HW_INJ"]
        dq_mask = [0b1111, 0b1111]
        inj_mask = [0b11, 0b10]  # second 1 fails NO_CBC_HW_INJ
        mask = build_gwosc_dq_mask(
            samples, dq_mask, dq_names, sample_rate_hz=2.0, inj_mask_1hz=inj_mask, inj_shortnames=inj_names
        )
        self.assertEqual(mask, [True, True, False, False])

    def test_find_event_hdf5_files_reads_offsource_index_primary_and_adjacent(self) -> None:
        ev = get_event_by_name("GW231123")
        with tempfile.TemporaryDirectory(prefix="r9_ring_idx_") as tmpd:
            root = Path(tmpd)
            ev_dir = root / "gwosc" / ev.common_name
            ev_dir.mkdir(parents=True)
            f_prim = ev_dir / "H-H1_prim.hdf5"
            f_adj1 = ev_dir / "H-H1_adj1.hdf5"
            f_adj2 = ev_dir / "H-H1_adj2.hdf5"
            for f in (f_prim, f_adj1, f_adj2):
                f.write_bytes(b"stub")
            idx_doc = {
                "schema": "physproof-r9-ring-offsource-index/v1",
                "files": [
                    {
                        "event": ev.common_name,
                        "detector": "H1",
                        "category": "adjacent_noise_files_4k_4096",
                        "local_relpath": f"gwosc/{ev.common_name}/H-H1_adj1.hdf5",
                        "gps_start": ev.gps_merger_s - 5000,
                        "gps_end": ev.gps_merger_s - 904,
                    },
                    {
                        "event": ev.common_name,
                        "detector": "H1",
                        "category": "strain_files_4k_4096",
                        "local_relpath": f"gwosc/{ev.common_name}/H-H1_prim.hdf5",
                        "gps_start": ev.gps_merger_s - 2000,
                        "gps_end": ev.gps_merger_s + 2096,
                    },
                    {
                        "event": ev.common_name,
                        "detector": "H1",
                        "category": "adjacent_noise_files_4k_4096",
                        "local_relpath": f"gwosc/{ev.common_name}/H-H1_adj2.hdf5",
                        "gps_start": ev.gps_merger_s + 2096,
                        "gps_end": ev.gps_merger_s + 6192,
                    },
                ],
            }
            (root / "offsource_index.json").write_text(json.dumps(idx_doc), encoding="utf-8")
            found = _find_event_hdf5_files(ev, data_dir=root, gwosc_dir=None)
            self.assertEqual(len(found["H1"]), 3)
            self.assertEqual(found["H1"][0].name, "H-H1_prim.hdf5")

    def test_cu_estimates_structure(self) -> None:
        cu = compute_colab_cu_estimates(5.0, n_vcpu_colab=8)
        self.assertEqual(cu["rates_cu_per_hr"], CU_RATES_PER_HR)
        self.assertGreater(cu["projected_cu_l4_1gpu"]["stage2_300_r2_300_r3"], 0.0)
        self.assertGreater(cu["projected_cu_a100_1gpu"]["stage2_300_r2_300_r3"], 0.0)
        self.assertGreater(cu["projected_cu_cpu_highram_8vcpu"]["stage2_300_r2_300_r3"], 0.0)

    def test_watch_emitter_matches_lab_ring_schema(self) -> None:
        buf = io.StringIO()
        w = RingRunnerWatch("ring-plant-01", "16eb52c", out=buf, clock=lambda: 1798900000.0)
        w.tick("planted signals", 10, 300, num={"accept_rate": 0.42, "rate_per_min": 12.5}, force=True)
        w.planted_state(
            done=10,
            of=300,
            held_truth=9,
            planted_rows=[[1.0, 0.5, 1.02, 1.5], [0.8, 0.3, 0.78, 1.2]],
            no_growth_done=5,
            no_growth_rows=[[1, -0.4, 0.02, 0.45]],
            false_grow_95=0,
            accept_rate=0.42,
            rate_per_min=12.5,
            now=True,
        )
        w.event_state(
            done=2,
            of=26,
            opened_events=[[15, 110.0, 175.0, 170.0, 0.4, 1.08, 1.8], [1, 130.0, 195.0, 190.0, 0.2, 1.05, 1.9]],
            combined_g=(0.55, 1.06, 1.55),
            combined_g_no_250114=(0.55, 1.06, 1.55),
            combined_g_no_250207=(0.55, 1.06, 1.55),
            echo_event_rows=[[15, 0.42, 0.31, 2.8], [1, 0.51, 0.62, 2.1]],
            now=True,
        )
        w.echo_state(
            done=2,
            of=26,
            echo_t_ms=91.5,
            waveform_points=[[2.0, 3.1], [10.0, -1.2], [50.0, 0.4]],
            noise_hist_points=[[-1.0, 12], [0.0, 45], [1.0, 8]],
            ev_echo_rows=[[15, 0.42, 0.31, 2.8]],
            echo_ev_stat=-0.45,
            echo_p=0.31,
            echo_r95=0.42,
            echo_g_min=2.8,
            echo_event="GW150914",
            noise_stretches=2000,
            noise_below_05=98,
            now=True,
        )
        w.end("done", part="planted signals", done=300, of=300)

        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 5)
        self.assertEqual(w.left_out, 0)
        for ln in lines:
            self.assertLessEqual(len(ln), RING_SAFE_MAX_LINE)
            parsed = watch_parse(ln)
            self.assertIsNotNone(parsed, f"Failed watch_parse: {ln}")
            job, kind, payload = parsed
            self.assertEqual(job, "ring")
            self.assertEqual(watch_problems(job, kind, payload), [])

        # Confirm BAD_TEXT ("proved") is refused gracefully without crashing
        res_bad = w.end("done", part="end", note="this proved the area law")
        self.assertIsNone(res_bad)
        self.assertEqual(w.left_out, 1)


class TestRingRunnerPipelines(unittest.TestCase):
    """End-to-end synthetic smoke tests for benchmark, stage1+resume, rehearse, and open-box."""

    def test_benchmark_synthetic_end_to_end_and_watch_lines(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r9_ring_test_bench_") as tmpd:
            out_dir = Path(tmpd) / "bench"
            buf = io.StringIO()
            rec = run_benchmark_cmd(
                out_dir=out_dir,
                run_id="ring-bench-test",
                plan_commit="16eb52c",
                backend="pn_inspiral",
                synthetic=True,
                n_signals=1,
                n_trap6_signals=20,
                n_outer_steps=16,
                burn_in=6,
                n_chains=1,
                sample_rate_hz=1024.0,
                emit_watch=True,
                watch_out=buf,
            )
            self.assertTrue(rec["benchmark_ok"])
            self.assertTrue(rec["trap6_precision_audit"]["gate_ok"])
            self.assertTrue(rec["checkpoint_resume_test"]["resume_bit_exact"])
            self.assertEqual(rec["closed_merger_windows_opened"], 0)
            self.assertEqual(rec["epistemic_grade"], "E0")
            self.assertEqual(rec["kernel_authority"], 0)
            self.assertEqual(rec["offsource_guard_s"], DEFAULT_OFFSOURCE_GUARD_S)
            self.assertGreater(rec["timed_signals"]["seconds_per_signal"], 0.0)
            receipt_path = out_dir / "benchmark_receipt.json"
            self.assertTrue(receipt_path.is_file())
            assert_zero_pii(receipt_path.read_text(encoding="utf-8"), context="benchmark_receipt")

            watch_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[WATCH|")]
            self.assertGreaterEqual(len(watch_lines), 4)
            for ln in watch_lines:
                self.assertIsNotNone(watch_parse(ln), f"Bad watch line: {ln}")

    def test_stage1_synthetic_and_resume_idempotency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r9_ring_test_st1_") as tmpd:
            out_dir = Path(tmpd) / "stage1"
            buf = io.StringIO()
            rec = run_stage_calibration(
                stage="stage1",
                out_dir=out_dir,
                run_id="ring-plant-01",
                plan_commit="16eb52c",
                backend="pn_inspiral",
                synthetic=True,
                n_r2=2,
                n_r3=2,
                n_e1=4,
                n_e2=4,
                n_e3=20,
                workers=1,
                sample_rate_hz=1024.0,
                n_outer_steps=12,
                burn_in=4,
                emit_watch=True,
                watch_out=buf,
            )
            self.assertEqual(rec["closed_merger_windows_opened"], 0)
            self.assertEqual(rec["r2_summary"]["total"], 2)
            self.assertEqual(rec["r3_summary"]["total"], 2)
            self.assertIn("trap3_cut_tone_sweep", rec)
            self.assertIn("trap1_joint_vs_independent", rec)
            self.assertIn("trap4_gw250207_h1_fault", rec)
            self.assertEqual(len(rec["r4_controls"]["details"]), 4)
            self.assertIn("echo_calibration", rec)
            self.assertTrue((out_dir / "stage1_checkpoint.json").is_file())
            self.assertTrue((out_dir / "stage1_receipt.json").is_file())
            assert_zero_pii((out_dir / "stage1_receipt.json").read_text(encoding="utf-8"), context="stage1_receipt")

            # Test seamless `--resume` reloads completed checkpoint without duplicating trials
            rec_resumed = run_stage_calibration(
                stage="stage1",
                out_dir=out_dir,
                run_id="ring-plant-01",
                plan_commit="16eb52c",
                backend="pn_inspiral",
                synthetic=True,
                n_r2=2,
                n_r3=2,
                n_e1=4,
                n_e2=4,
                n_e3=20,
                workers=1,
                resume=True,
                sample_rate_hz=1024.0,
                n_outer_steps=12,
                burn_in=4,
                emit_watch=False,
            )
            self.assertEqual(len(rec_resumed["r2_summary"]["trials"]), 2)
            self.assertEqual(len(rec_resumed["r3_summary"]["trials"]), 2)

            watch_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[WATCH|")]
            self.assertGreaterEqual(len(watch_lines), 3)
            for ln in watch_lines:
                self.assertIsNotNone(watch_parse(ln))

    def test_open_box_fail_closed_gates_and_sequential_opening(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r9_ring_test_ob_") as tmpd:
            out_dir = Path(tmpd) / "boxes"
            cfg_path = Path(tmpd) / "frozen_plan.json"
            cfg = _make_valid_frozen_config("16eb52c")
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            # 1) Fail closed if result_commit == plan_commit
            with self.assertRaises(ValueError):
                run_rehearse_or_open_box(
                    mode="rehearse",
                    out_dir=out_dir,
                    frozen_plan_commit="16eb52c",
                    frozen_config_path=cfg_path,
                    result_commit="16eb52c",
                    run_id="ring-event-00",
                    backend="pn_inspiral",
                    synthetic=True,
                    n_outer_steps=12,
                    burn_in=4,
                    n_e3=0,
                )

            # 2) Fail closed if pass marks mutated post-hoc
            bad_cfg_path = Path(tmpd) / "mutated_plan.json"
            bad_cfg = _make_valid_frozen_config("16eb52c")
            bad_cfg["actual_marks"] = {**bad_cfg["frozen_marks"], "R2": "200..300 / 300"}
            bad_cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_rehearse_or_open_box(
                    mode="rehearse",
                    out_dir=out_dir,
                    frozen_plan_commit="16eb52c",
                    frozen_config_path=bad_cfg_path,
                    result_commit="abcdef1",
                    run_id="ring-event-00",
                    backend="pn_inspiral",
                    synthetic=True,
                    n_outer_steps=12,
                    burn_in=4,
                    n_e3=0,
                )

            # 3) Fail closed if trying to open Box 1 or Box 27 BEFORE rehearsal GW150914
            with self.assertRaises(ValueError):
                run_rehearse_or_open_box(
                    mode="open-box",
                    out_dir=out_dir,
                    frozen_plan_commit="16eb52c",
                    frozen_config_path=cfg_path,
                    result_commit="abcdef1",
                    run_id="ring-event-01",
                    backend="pn_inspiral",
                    synthetic=True,
                    target_box_indices=[1],
                    n_outer_steps=12,
                    burn_in=4,
                    n_e3=0,
                )

            # 4) Open rehearsal (GW150914) FIRST -> succeeds!
            buf_reh = io.StringIO()
            rec_reh = run_rehearse_or_open_box(
                mode="rehearse",
                out_dir=out_dir,
                frozen_plan_commit="16eb52c",
                frozen_config_path=cfg_path,
                result_commit="abcdef1",
                run_id="ring-event-00",
                backend="pn_inspiral",
                synthetic=True,
                n_outer_steps=12,
                burn_in=4,
                n_e3=0,
                emit_watch=True,
                watch_out=buf_reh,
            )
            self.assertEqual(rec_reh["opened_count"], 1)
            self.assertEqual(rec_reh["opened_events"][0]["short_name"], "GW150914")
            self.assertIsNotNone(rec_reh["opened_events"][0]["rehearsal_r1"])

            # 5) Fail closed if trying to skip Box 1 and open Box 2 directly
            with self.assertRaises(ValueError):
                run_rehearse_or_open_box(
                    mode="open-box",
                    out_dir=out_dir,
                    frozen_plan_commit="16eb52c",
                    frozen_config_path=cfg_path,
                    result_commit="abcdef1",
                    run_id="ring-event-01",
                    backend="pn_inspiral",
                    synthetic=True,
                    target_box_indices=[2],
                    n_outer_steps=12,
                    burn_in=4,
                    n_e3=0,
                )

            # 6) Open Box 1 (GW200224) next -> succeeds and updates combined views + watch!
            buf_b1 = io.StringIO()
            rec_b1 = run_rehearse_or_open_box(
                mode="open-box",
                out_dir=out_dir,
                frozen_plan_commit="16eb52c",
                frozen_config_path=cfg_path,
                result_commit="abcdef1",
                run_id="ring-event-01",
                backend="pn_inspiral",
                synthetic=True,
                target_box_indices=[1],
                n_outer_steps=12,
                burn_in=4,
                n_e3=0,
                emit_watch=True,
                watch_out=buf_b1,
            )
            self.assertEqual(rec_b1["opened_count"], 2)
            self.assertEqual([e["short_name"] for e in rec_b1["opened_events"]], ["GW150914", "GW200224"])
            for view_key in ("g_all", "g_without_gw250114", "g_without_gw250207", "g_without_gw250114_and_gw250207", "without_GW240621"):
                self.assertIn(view_key, rec_b1["combined_g_views"])
            assert_zero_pii(
                (out_dir / "cumulative_open_box_receipt.json").read_text(encoding="utf-8"),
                context="cumulative_open_box_receipt",
            )
            lines_b1 = [ln for ln in buf_b1.getvalue().splitlines() if ln.startswith("[WATCH|")]
            self.assertGreaterEqual(len(lines_b1), 2)
            found_ev_area = False
            found_echo_wave = False
            for ln in lines_b1:
                parsed = watch_parse(ln)
                self.assertIsNotNone(parsed)
                ser = parsed[2].get("series", {})
                if "ev_area" in ser and "ev_g" in ser:
                    found_ev_area = True
                if "echo_wave" in ser:
                    found_echo_wave = True
            self.assertTrue(found_ev_area)
            self.assertTrue(found_echo_wave)

    def test_cli_main_benchmark_synthetic(self) -> None:
        parser = build_arg_parser()
        parsed = parser.parse_args(["benchmark", "--synthetic", "--n-signals", "1"])
        self.assertEqual(parsed.command, "benchmark")
        with tempfile.TemporaryDirectory(prefix="r9_ring_cli_") as tmpd:
            rc = runner_main(
                [
                    "benchmark",
                    "--synthetic",
                    "--backend",
                    "pn_inspiral",
                    "--n-signals",
                    "1",
                    "--n-trap6-signals",
                    "20",
                    "--n-steps",
                    "12",
                    "--burn-in",
                    "4",
                    "--n-chains",
                    "1",
                    "--sample-rate-hz",
                    "1024",
                    "--out-dir",
                    tmpd,
                    "--no-watch",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmpd) / "benchmark_receipt.json").is_file())


if __name__ == "__main__":
    unittest.main()
