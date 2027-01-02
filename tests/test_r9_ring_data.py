"""Comprehensive pure-stdlib positive and negative unit tests for `campaigns/r9_ring/`.

Runs with bare `python3 -m unittest tests/test_r9_ring_data.py -v` (zero third-party dependencies).
Every fail-closed guard has separate atomic positive and negative control test methods so
each single-guard weakening mutant in `guards/guard_mutation.py` keeps the positive control
passing while killing the mutant cleanly on the negative control.
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
import random
import tempfile
import unittest

from campaigns.r9_ring.catalog import (
    EXCLUSION_CATALOG_GLITCH,
    EXCLUSION_MASS_RATIO_GT_6,
    EXCLUSION_NO_STRAIN_DATA,
    FROZEN_CATALOG_27,
    GWOSC_CREDIT_LINE,
    GWOSC_DATA_LICENSE_SPDX,
    LOW_MASS_16KHZ_EVENTS,
    NOTE_GWOSC_L1_CBC_CAT2_VETO,
    NOTE_GWTC5_HIGH_FREQ_SPURIOUS,
    NOTE_GWTC5_L1_LOW_FREQ_GLITCH_30HZ,
    TRAP2_THREE_LOUDEST_MULTI_DETECTOR,
    TRAP4_H1_CALIBRATION_UNCERTAIN,
    TRAP7_SINGLE_DETECTOR,
    TRAP8_HIGH_MASS_SPIN_MODEL_DISAGREEMENT,
    RingEventSpec,
    classify_pre_opening_exclusion,
    compare_against_frozen_catalog,
    filter_gwosc_allevents,
    get_detector_frame_final_mass_msun,
    get_effective_chi_eff,
    get_event_by_name,
    get_opening_order,
    verify_manifest_sha256,
)
from campaigns.r9_ring.guards import (
    R9_RING_MAX_EPISTEMIC_GRADE,
    R9_RING_TRUST_TIER,
    assert_blind_box_opening_order,
    assert_no_copyleft_ring_packages,
    assert_plan_frozen_before_result,
    assert_ring_clean_text,
    assert_ring_epistemic_ceiling,
    assert_ring_spdx_clean,
    assert_trap1_joint_covariance,
    assert_trap4_calibration_policy,
    assert_trap5_noise_exclusion,
    assert_trap6_fp32_fp64_parity,
    evaluate_e1_echo_recovery,
    evaluate_e2_echo_upper_limit,
    evaluate_e3_noise_pvalues,
    evaluate_r1_benchmarks,
    evaluate_r2_coverage,
    evaluate_r3_false_growth,
    evaluate_r4_planted_mistakes,
    evaluate_r5_second_implementation,
)
from campaigns.r9_ring.noise import (
    E3_MIN_GAP_S,
    E3_MIN_NON_OVERLAPPING_STRETCHES,
    NoiseStretch,
    assert_noise_window_excludes_event,
    assert_stretch_data_clean,
    assert_stretches_non_overlapping,
    build_gwosc_dq_mask,
    build_joint_toeplitz_covariance,
    check_cross_block_coupling,
    estimate_acf_from_segments,
    estimate_welch_psd,
    joint_covariance_cholesky,
    psd_to_acf,
    slice_non_overlapping_noise_stretches,
    whiten_and_loglike_joint,
)
from campaigns.r9_ring.watch_bridge import (
    MAX_LINE,
    RING_NUM_KEYS,
    RING_SAFE_MAX_LINE,
    RING_SERIES_KEYS,
    Watch,
    bits,
    emit_echo_state,
    emit_event_state,
    emit_planted_state,
    make,
    parse,
    validate_ring_run_name,
)


def _sample_manifest(
    relpath: str = "gwosc/GW150914/H-H1_LOSC_4_V1-1126256640-4096.hdf5",
    sha: str = "a" * 64,
) -> dict:
    return {
        "schema": "physproof-r9-ring-gwosc-manifest/v1",
        "created_utc": "2027-01-02T02:26:00Z",
        "data_license_spdx": GWOSC_DATA_LICENSE_SPDX,
        "zero_raw_data_in_git": True,
        "gwosc_credit_line": GWOSC_CREDIT_LINE,
        "events": [
            {
                "box_index": 15,
                "common_name": "GW150914",
                "gwosc_version_key": "GW150914-v4",
                "catalog": "GWTC-2.1-confident",
                "strain_files_4k_4096": [
                    {
                        "detector": "H1",
                        "url": "https://gwosc.org/archive/data/O1/1126170624/H-H1_LOSC_4_V1-1126256640-4096.hdf5",
                        "filename": "H-H1_LOSC_4_V1-1126256640-4096.hdf5",
                        "downloaded": True,
                        "local_relpath": relpath,
                        "sha256": sha,
                    }
                ],
            }
        ],
    }


class TestCatalogAndManifest(unittest.TestCase):
    def test_frozen_catalog_has_27_quietest_first_events(self) -> None:
        self.assertEqual(len(FROZEN_CATALOG_27), 27)
        self.assertEqual([e.box_index for e in FROZEN_CATALOG_27], list(range(1, 28)))
        snrs = [e.network_snr for e in FROZEN_CATALOG_27]
        self.assertEqual(snrs, sorted(snrs))
        self.assertEqual(FROZEN_CATALOG_27[0].short_name, "GW200224")
        self.assertEqual(FROZEN_CATALOG_27[-1].short_name, "GW250114")

        low_mass_seen = set()
        total_16k_urls = 0
        for ev in FROZEN_CATALOG_27:
            self.assertGreaterEqual(ev.network_snr, 20.0)
            self.assertGreaterEqual(ev.mass_1_source_msun, 5.0)
            self.assertGreaterEqual(ev.mass_2_source_msun, 5.0)
            self.assertLessEqual(ev.mass_ratio_q, 6.0)
            # Zero None final_mass_source_msun crashes across all 27 events
            mf_det = get_detector_frame_final_mass_msun(ev)
            self.assertGreater(mf_det, 10.0)
            # Safe chi_eff accessor handles None on GW251014 and GW240621 cleanly
            chi_val = get_effective_chi_eff(ev, default=0.0)
            self.assertLessEqual(abs(chi_val), 1.0)
            if ev.common_name in LOW_MASS_16KHZ_EVENTS:
                low_mass_seen.add(ev.common_name)
                self.assertEqual(ev.recommended_sample_rate_hz, 16384)
                self.assertEqual(len(ev.strain_urls_16k_4096), len(ev.detectors))
                total_16k_urls += len(ev.strain_urls_16k_4096)
            else:
                self.assertEqual(ev.recommended_sample_rate_hz, 4096)

        self.assertEqual(low_mass_seen, LOW_MASS_16KHZ_EVENTS)
        self.assertEqual(total_16k_urls, 21)

    def test_trap_and_exclusion_flags_on_key_events(self) -> None:
        gw250207 = get_event_by_name("GW250207")
        self.assertIn(TRAP4_H1_CALIBRATION_UNCERTAIN, gw250207.trap_flags)
        self.assertFalse(gw250207.include_in_primary_sum_by_default)
        self.assertEqual(gw250207.detectors, ("L1", "V1"))

        gw230814 = get_event_by_name("GW230814")
        self.assertEqual(gw230814.detectors, ("L1",))
        self.assertIn(TRAP7_SINGLE_DETECTOR, gw230814.trap_flags)

        gw250701 = get_event_by_name("GW250701_231746")
        self.assertEqual(gw250701.detectors, ("L1",))
        self.assertEqual(gw250701.box_index, 12)
        self.assertIn(TRAP7_SINGLE_DETECTOR, gw250701.trap_flags)
        self.assertEqual(
            TRAP2_THREE_LOUDEST_MULTI_DETECTOR,
            ("GW250114_082203", "GW250207_115645", "GW240920_124024"),
        )

        gw190521 = get_event_by_name("GW190521_074359")
        self.assertEqual(gw190521.gwosc_version_key, "GW190521_074359-v2")
        self.assertEqual(gw190521.catalog, "GWTC-2.1-confident")
        self.assertEqual(gw190521.box_index, 14)
        self.assertEqual(gw190521.final_mass_source_msun, 72.6)

        gw240621 = get_event_by_name("GW240621")
        self.assertFalse(classify_pre_opening_exclusion(gw240621)[0])
        self.assertIn(NOTE_GWTC5_HIGH_FREQ_SPURIOUS, gw240621.trap_flags)
        self.assertIsNone(gw240621.chi_eff)
        self.assertEqual(get_effective_chi_eff(gw240621), 0.0)

        gw241127 = get_event_by_name("GW241127")
        self.assertIn(NOTE_GWTC5_L1_LOW_FREQ_GLITCH_30HZ, gw241127.trap_flags)

        gw231123 = get_event_by_name("GW231123")
        self.assertIn(TRAP8_HIGH_MASS_SPIN_MODEL_DISAGREEMENT, gw231123.trap_flags)
        self.assertEqual(len(gw231123.adjacent_noise_urls_4k_4096), 4)

        gw200129 = get_event_by_name("GW200129")
        self.assertIn(NOTE_GWOSC_L1_CBC_CAT2_VETO, gw200129.trap_flags)
        self.assertFalse(gw200129.include_in_e4_primary)
        excl, reasons = classify_pre_opening_exclusion(gw200129)
        self.assertTrue(excl)
        self.assertEqual(reasons, (EXCLUSION_CATALOG_GLITCH,))

        order = get_opening_order(include_rehearsal_first=True, exclude_pre_opening=True)
        self.assertEqual(order[0].short_name, "GW150914")
        self.assertEqual(order[1].short_name, "GW200224")
        self.assertEqual(order[-1].short_name, "GW250114")
        self.assertNotIn("GW200129_065458", [e.common_name for e in order])

    def test_pre_opening_exclusion_positive(self) -> None:
        clean_ev = get_event_by_name("GW150914")
        excl, reasons = classify_pre_opening_exclusion(clean_ev)
        self.assertFalse(excl)
        self.assertEqual(reasons, ())

    def test_pre_opening_exclusion_negative(self) -> None:
        no_data_ev = RingEventSpec(
            box_index=1, short_name="GW_ND", common_name="GW_ND", gwosc_version_key="GW_ND-v1",
            catalog="TEST", observing_run="O4", gps_merger_s=1e9, network_snr=25.0,
            mass_1_source_msun=30.0, mass_2_source_msun=20.0, chi_eff=0.0,
            final_mass_source_msun=48.0, redshift=0.1, detectors=(),
            strain_detectors_listed=(), has_strain_data=False,
        )
        excl_nd, r_nd = classify_pre_opening_exclusion(no_data_ev)
        self.assertTrue(excl_nd)
        self.assertIn(EXCLUSION_NO_STRAIN_DATA, r_nd)

        high_q_ev = RingEventSpec(
            box_index=2, short_name="GW_Q", common_name="GW_Q", gwosc_version_key="GW_Q-v1",
            catalog="TEST", observing_run="O4", gps_merger_s=1e9, network_snr=25.0,
            mass_1_source_msun=65.0, mass_2_source_msun=10.0, chi_eff=0.0,
            final_mass_source_msun=73.0, redshift=0.1, detectors=("H1", "L1"),
            strain_detectors_listed=("H1", "L1"),
        )
        excl_q, r_q = classify_pre_opening_exclusion(high_q_ev)
        self.assertTrue(excl_q)
        self.assertEqual(r_q, (EXCLUSION_MASS_RATIO_GT_6,))

        glitch_ev = get_event_by_name("GW200129")
        excl_g, r_g = classify_pre_opening_exclusion(glitch_ev)
        self.assertTrue(excl_g)
        self.assertEqual(r_g, (EXCLUSION_CATALOG_GLITCH,))

    def test_filter_gwosc_allevents_and_diff(self) -> None:
        payload = {
            "events": {
                "GW150914-v3": {
                    "commonName": "GW150914", "version": 3, "catalog.shortName": "GWTC-1-confident",
                    "GPS": 1126259462.4, "network_matched_filter_snr": 25.2,
                    "mass_1_source": 35.6, "mass_2_source": 30.6, "chi_eff": -0.01,
                },
                "GW150914-v4": {
                    "commonName": "GW150914", "version": 4, "catalog.shortName": "GWTC-2.1-confident",
                    "GPS": 1126259462.4, "network_matched_filter_snr": 26.0,
                    "mass_1_source": 34.6, "mass_2_source": 30.0, "chi_eff": -0.04,
                },
                "GW170817-v3": {
                    "commonName": "GW170817", "version": 3, "catalog.shortName": "GWTC-1-confident",
                    "GPS": 1187008882.4, "network_matched_filter_snr": 33.0,
                    "mass_1_source": 1.46, "mass_2_source": 1.27,
                },
                "GW250210_123213-v1": {
                    "commonName": "GW250210_123213", "version": 1, "catalog.shortName": "GWTC-6.0",
                    "GPS": 1423225951.0, "network_matched_filter_snr": 34.4,
                    "mass_1_source": None, "mass_2_source": None,
                },
                "GW_QUIET-v1": {
                    "commonName": "GW_QUIET", "version": 1, "catalog.shortName": "GWTC-6.0",
                    "GPS": 1400000000.0, "network_matched_filter_snr": 19.9,
                    "mass_1_source": 35.0, "mass_2_source": 30.0,
                },
            }
        }
        matched = filter_gwosc_allevents(payload)
        self.assertEqual([m["common_name"] for m in matched], ["GW150914"])
        self.assertEqual(matched[0]["gwosc_version_key"], "GW150914-v4")
        self.assertEqual(matched[0]["network_snr"], 26.0)

        diff = compare_against_frozen_catalog(matched, frozen_catalog=(get_event_by_name("GW150914"),))
        self.assertTrue(diff["exact_match"])

        matched[0]["network_snr"] = 25.2
        diff2 = compare_against_frozen_catalog(matched, frozen_catalog=(get_event_by_name("GW150914"),))
        self.assertFalse(diff2["exact_match"])
        self.assertEqual(len(diff2["snr_diffs"]), 1)

    def test_verify_manifest_sha256_positive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "gwosc/GW150914/H-H1_LOSC_4_V1-1126256640-4096.hdf5"
            f.parent.mkdir(parents=True, exist_ok=True)
            content = b"synthetic-hdf5-header-bytes-for-hash-test"
            f.write_bytes(content)
            good_sha = hashlib.sha256(content).hexdigest()
            m = _sample_manifest(sha=good_sha)
            ok, errs = verify_manifest_sha256(m, data_root=root, require_files_present=True)
            self.assertTrue(ok, msg=str(errs))

    def test_verify_manifest_sha256_negative(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "gwosc/GW150914/H-H1_LOSC_4_V1-1126256640-4096.hdf5"
            f.parent.mkdir(parents=True, exist_ok=True)
            content = b"synthetic-hdf5-header-bytes-for-hash-test"
            f.write_bytes(content)
            good_sha = hashlib.sha256(content).hexdigest()

            bad_m = _sample_manifest(sha="0" * 64)
            ok_bad, errs_bad = verify_manifest_sha256(bad_m, data_root=root)
            self.assertFalse(ok_bad)
            self.assertTrue(any("sha256_mismatch" in e for e in errs_bad))

            no_credit = _sample_manifest(sha=good_sha)
            no_credit["gwosc_credit_line"] = "short"
            ok_nc, errs_nc = verify_manifest_sha256(no_credit, data_root=root)
            self.assertFalse(ok_nc)
            self.assertTrue(any("credit_line" in e for e in errs_nc))

            trav = _sample_manifest(relpath="../outside.hdf5", sha=good_sha)
            ok_tr, errs_tr = verify_manifest_sha256(trav, data_root=root)
            self.assertFalse(ok_tr)
            self.assertTrue(any("invalid_relpath" in e for e in errs_tr))

            bad_url = _sample_manifest(sha=good_sha)
            bad_url["events"][0]["strain_files_4k_4096"][0]["url"] = "https://example.org/file.hdf5"
            ok_u, errs_u = verify_manifest_sha256(bad_url, data_root=root)
            self.assertFalse(ok_u)
            self.assertTrue(any("untrusted_url" in e for e in errs_u))


class TestNoiseAndCovariance(unittest.TestCase):
    def test_trap5_noise_exclusion_positive(self) -> None:
        assert_noise_window_excludes_event(1000.0, 1020.0, t_merger_s=1100.0, guard_pre_s=16.0, guard_post_s=16.0)
        assert_noise_window_excludes_event(1150.0, 1180.0, t_merger_s=1100.0, guard_pre_s=16.0, guard_post_s=16.0)

    def test_trap5_noise_exclusion_negative(self) -> None:
        with self.assertRaises(ValueError):
            assert_noise_window_excludes_event(1080.0, 1120.0, t_merger_s=1100.0, guard_pre_s=16.0, guard_post_s=16.0)
        with self.assertRaises(ValueError):
            assert_noise_window_excludes_event(1050.0, 1090.0, t_merger_s=1100.0, guard_pre_s=16.0, guard_post_s=16.0)
        with self.assertRaises(ValueError):
            assert_noise_window_excludes_event(1050.0, 1084.0, t_merger_s=1100.0, guard_pre_s=16.0, guard_post_s=16.0)
        with self.assertRaises(ValueError):
            assert_noise_window_excludes_event(1000.0, 1020.0, t_merger_s=1100.0, guard_pre_s=0.5, guard_post_s=16.0)
        with self.assertRaises(ValueError):
            assert_noise_window_excludes_event(
                1200.0, 1210.0, t_merger_s=1100.0, veto_intervals=((1205.0, 1207.0),)
            )

    def test_e3_non_overlapping_stretch_slicer_positive(self) -> None:
        self.assertEqual(E3_MIN_NON_OVERLAPPING_STRETCHES, 2000)
        self.assertEqual(E3_MIN_GAP_S, 0.25)
        stretches = slice_non_overlapping_noise_stretches(
            data_start_s=1000000.0,
            data_end_s=1004096.0,
            t_merger_s=1002500.0,
            stretch_duration_s=1.5,
            guard_pre_s=16.0,
            guard_post_s=16.0,
            min_gap_s=0.25,
            veto_intervals=((1001000.0, 1001010.0),),
            detector="H1",
            min_stretches=2000,
        )
        self.assertGreaterEqual(len(stretches), 2000)
        res = assert_stretches_non_overlapping(
            stretches,
            t_merger_s=1002500.0,
            min_gap_s=0.25,
            veto_intervals=((1001000.0, 1001010.0),),
            min_count=2000,
        )
        self.assertTrue(res["non_overlapping_verified"])
        self.assertEqual(res["min_gap_s_verified"], 0.25)
        assert_stretch_data_clean([0.1, -0.2, 0.3], dq_mask=[True, True, True])

    def test_e3_non_overlapping_stretch_slicer_negative(self) -> None:
        bad_pair = [
            NoiseStretch(0, 1000000.0, 1000002.0, "H1"),
            NoiseStretch(1, 1000001.5, 1000003.5, "H1"),
        ]
        with self.assertRaises(ValueError):
            assert_stretches_non_overlapping(bad_pair, t_merger_s=1002500.0, min_count=2)

        # Insufficient inter-stretch gap (< 0.25 s) must fail closed
        tight_pair = [
            NoiseStretch(0, 1000000.0, 1000001.5, "H1"),
            NoiseStretch(1, 1000001.6, 1000003.1, "H1"),
        ]
        with self.assertRaises(ValueError):
            assert_stretches_non_overlapping(tight_pair, t_merger_s=1002500.0, min_gap_s=0.25, min_count=2)

        # Zero gap requested must fail closed against E3_MIN_GAP_S = 0.25 (both slicer and assertion)
        spaced_pair = [
            NoiseStretch(0, 1000000.0, 1000001.5, "H1"),
            NoiseStretch(1, 1000002.0, 1000003.5, "H1"),
        ]
        with self.assertRaises(ValueError):
            assert_stretches_non_overlapping(spaced_pair, t_merger_s=1002500.0, min_gap_s=0.0, min_count=2)
        with self.assertRaises(ValueError):
            slice_non_overlapping_noise_stretches(
                data_start_s=1000000.0,
                data_end_s=1004096.0,
                t_merger_s=1002500.0,
                stretch_duration_s=1.5,
                min_gap_s=0.0,
                min_stretches=2000,
            )

        # Too few stretches (< 2000) must fail closed
        with self.assertRaises(ValueError):
            slice_non_overlapping_noise_stretches(
                data_start_s=1000000.0,
                data_end_s=1002000.0,
                t_merger_s=1001000.0,
                stretch_duration_s=1.5,
                min_gap_s=0.25,
                min_stretches=2000,
            )

        # NaN and DQ-gap stretches must fail closed
        with self.assertRaises(ValueError):
            assert_stretch_data_clean([0.1, float("nan"), 0.3])
        with self.assertRaises(ValueError):
            assert_stretch_data_clean([0.1, 0.2, 0.3], dq_mask=[True, False, True])

        # GWOSC HDF5 DQ bitmask + finite strain filter catches DATA=0 NaN & CBC_CAT3 / NO_CBC_HW_INJ dropouts
        shortnames = ["DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3", "NO_CBC_HW_INJ"]
        all_good_bits = (1 << 0) | (1 << 3) | (1 << 4)
        missing_cat3 = (1 << 0) | (1 << 4)
        mask = build_gwosc_dq_mask(
            strain_samples=[float("nan"), 1.0, 2.0, 3.0, 4.0, 5.0],
            dq_mask_1hz=[all_good_bits, missing_cat3, all_good_bits],
            dq_shortnames=shortnames,
            sample_rate_hz=2.0,
        )
        self.assertEqual(mask, [False, True, False, False, True, True])

    def test_psd_to_acf_exact_parseval_positive(self) -> None:
        # Exact discrete Parseval for even N=16 white noise (variance sigma^2 = 9.0, fs = 64 Hz):
        # estimate_welch_psd puts S_1[0]=S_1[N/2]=sigma^2/fs and interior S_1[k]=2*sigma^2/fs.
        fs = 64.0
        n_full = 16
        sigma2 = 9.0
        psd_white = [sigma2 / fs] + [2.0 * sigma2 / fs] * (n_full // 2 - 1) + [sigma2 / fs]
        acf = psd_to_acf(psd_white, sample_rate_hz=fs, max_lag=8)
        self.assertAlmostEqual(acf[0], sigma2, places=12)
        for lag in range(1, 8):
            self.assertAlmostEqual(acf[lag], 0.0, places=12)

    def test_psd_to_acf_exact_parseval_dc_nyquist_negative_control(self) -> None:
        # Pure DC and pure Nyquist bins must carry full 1.0x weight (not 0.5x!) for Parseval equality.
        fs = 32.0
        n_bins = 9  # N = 16, df = 2.0
        psd_dc = [4.0] + [0.0] * (n_bins - 1)
        acf_dc = psd_to_acf(psd_dc, sample_rate_hz=fs, max_lag=4)
        self.assertAlmostEqual(acf_dc[0], 8.0, places=12)
        self.assertAlmostEqual(acf_dc[1], 8.0, places=12)

        psd_nyq = [0.0] * (n_bins - 1) + [4.0]
        acf_nyq = psd_to_acf(psd_nyq, sample_rate_hz=fs, max_lag=4)
        self.assertAlmostEqual(acf_nyq[0], 8.0, places=12)
        self.assertAlmostEqual(acf_nyq[1], -8.0, places=12)

    def test_build_joint_toeplitz_short_acf_positive(self) -> None:
        acf = [4.0 * (0.7 ** k) for k in range(11)]
        cov = build_joint_toeplitz_covariance(acf, [0, 1, 2], [8, 9, 10])
        self.assertEqual(len(cov), 6)
        self.assertAlmostEqual(cov[0][5], acf[10], places=12)

    def test_build_joint_toeplitz_short_acf_negative(self) -> None:
        # max_lag_needed = 10 - 0 = 10 -> len(acf) == 10 is too short and MUST fail closed
        acf_short = [4.0 * (0.7 ** k) for k in range(10)]
        with self.assertRaises(ValueError):
            build_joint_toeplitz_covariance(acf_short, [0, 1, 2], [8, 9, 10])

    def test_welch_psd_and_acf_pure_stdlib_white_noise(self) -> None:
        rng = random.Random(20270101)
        fs = 64.0
        n_samp = 32
        segs = []
        for k in range(20):
            s0 = 1000.0 + k * 2.0
            samples = [rng.gauss(0.0, 2.0) for _ in range(n_samp)]
            segs.append((s0, s0 + n_samp / fs, samples))

        freqs, psd = estimate_welch_psd(
            segs, sample_rate_hz=fs, t_merger_s=5000.0, use_median=False, use_numpy=False
        )
        self.assertEqual(len(freqs), n_samp // 2 + 1)
        self.assertTrue(all(p >= 0.0 and math.isfinite(p) for p in psd))
        acf_wk = psd_to_acf(psd, sample_rate_hz=fs, max_lag=8)
        self.assertGreater(acf_wk[0], 1.5)
        self.assertLess(acf_wk[0], 7.5)

        acf_td = estimate_acf_from_segments(segs, max_lag=8, t_merger_s=5000.0)
        self.assertGreater(acf_td[0], 1.5)
        self.assertLess(acf_td[0], 7.5)

        bad_segs = [(4995.0, 5005.0, [0.1] * n_samp)]
        with self.assertRaises(ValueError):
            estimate_welch_psd(bad_segs, sample_rate_hz=fs, t_merger_s=5000.0, use_numpy=False)

    def test_trap1_joint_toeplitz_covariance_and_cholesky(self) -> None:
        acf = [4.0 * (0.7 ** k) for k in range(32)]
        pre_idx = [0, 1, 2, 3, 4]
        post_idx = [7, 8, 9, 10]
        cov = build_joint_toeplitz_covariance(acf, pre_idx, post_idx)
        self.assertEqual(len(cov), 9)
        self.assertAlmostEqual(cov[4][5], 4.0 * (0.7 ** 3), places=12)
        coupling = check_cross_block_coupling(cov, n_pre=5)
        self.assertGreater(coupling["cross_to_diag_ratio"], 0.05)

        chol = joint_covariance_cholesky(cov)
        resid = [0.2 * (i - 4) for i in range(9)]
        w, logl = whiten_and_loglike_joint(resid, chol)
        self.assertEqual(len(w), 9)
        self.assertTrue(math.isfinite(logl))
        for i in range(9):
            for j in range(9):
                prod = sum(chol[i][k] * chol[j][k] for k in range(min(i, j) + 1))
                self.assertAlmostEqual(prod, cov[i][j], places=10)

        with self.assertRaises(ValueError):
            build_joint_toeplitz_covariance(acf, [0, 1, 5], [5, 6, 7])
        with self.assertRaises(ValueError):
            joint_covariance_cholesky([[1.0, 2.0], [2.0, 1.0]])


class TestWatchBridge(unittest.TestCase):
    def test_wire_protocol_positive(self) -> None:
        good = {
            "v": 1, "run": "ring-plant-01", "n": 1, "t": 1798900000,
            "plan": "ed9ef04", "part": "planted signals", "done": 10, "of": 300,
            "num": {"held_truth": 9},
        }
        line = make("ring", "tick", good)
        self.assertEqual(parse(line + "\n"), ("ring", "tick", good))
        self.assertEqual(bits([True, False, True]), 5)
        self.assertEqual(validate_ring_run_name("ring-event-01"), "ring-event-01")

    def test_wire_protocol_negative(self) -> None:
        good = {
            "v": 1, "run": "ring-plant-01", "n": 1, "t": 1798900000,
            "plan": "ed9ef04", "part": "planted signals", "done": 10, "of": 300,
            "num": {"held_truth": 9},
        }
        for bad_patch in (
            {"note": "mark R1 passed"},
            {"note": "proved area theorem"},
            {"part": "/home/user/secret"},
            {"note": "api key leaked"},
            {"plan": "main"},
            {"done": float("nan")},
        ):
            with self.assertRaises(ValueError, msg=str(bad_patch)):
                make("ring", "tick", {**good, **bad_patch})

        with self.assertRaises(ValueError):
            validate_ring_run_name("swing-net-01")

    def test_ring_state_emitters_stay_under_2800_chars_at_worst_case(self) -> None:
        now = [1798900000.0]
        w = Watch("ring", "ring-plant-01", "ed9ef04", out=io.StringIO(), clock=lambda: now[0])

        planted_60 = [[0.987654, 0.412345, 0.991234, 1.543219] for _ in range(60)]
        no_growth_20 = [[0.0, -0.5, 0.02, 0.55] for _ in range(20)]
        line_p = emit_planted_state(
            w, done=300, of=300, held_truth=271, last_planted_rows=planted_60,
            no_growth_done=300, last_no_growth_rows=no_growth_20,
            false_grow_95=12, accept_rate=0.41, rate_per_min=3.01, now=True, strict=True,
        )
        assert line_p is not None
        self.assertLessEqual(len(line_p), RING_SAFE_MAX_LINE)
        self.assertLess(len(line_p), MAX_LINE)
        parsed_p = parse(line_p)
        assert parsed_p is not None
        self.assertEqual(len(parsed_p[2]["series"]["planted"]), 40)
        self.assertEqual(len(parsed_p[2]["series"]["no_growth"]), 20)
        self.assertTrue(set(parsed_p[2]["series"]).issubset(RING_SERIES_KEYS))
        self.assertTrue(set(parsed_p[2]["num"]).issubset(RING_NUM_KEYS))
        self.assertEqual(parsed_p[2]["num"]["planted"], 300)
        self.assertEqual(parsed_p[2]["num"]["expected_held"], 270.0)

        w_ev = Watch("ring", "ring-event-01", "ed9ef04", out=io.StringIO(), clock=lambda: now[0])
        all_27 = [[i, 234567.89, 345678.91, 341234.56, 0.45, 1.02, 1.58] for i in range(1, 28)]
        line_e = emit_event_state(
            w_ev, done=27, of=27, opened_events=all_27,
            combined_g=(0.72, 1.01, 1.29),
            combined_g_no_250114=(0.55, 0.96, 1.38),
            combined_g_no_250207=(0.71, 1.00, 1.28),
            now=True, strict=True,
        )
        assert line_e is not None
        self.assertLessEqual(len(line_e), RING_SAFE_MAX_LINE)
        parsed_e = parse(line_e)
        assert parsed_e is not None
        self.assertEqual(len(parsed_e[2]["series"]["ev_area"]), 27)
        self.assertEqual(len(parsed_e[2]["series"]["ev_g"]), 27)
        self.assertTrue(set(parsed_e[2]["series"]).issubset(RING_SERIES_KEYS))
        self.assertTrue(set(parsed_e[2]["num"]).issubset(RING_NUM_KEYS))
        self.assertIn("g_all", parsed_e[2]["num"])
        self.assertIn("g_no_loud", parsed_e[2]["num"])
        self.assertIn("g_no_cal", parsed_e[2]["num"])

        w_ec = Watch("ring", "ring-echo-01", "ed9ef04", out=io.StringIO(), clock=lambda: now[0])
        wf = [[i * 0.5, math.sin(i * 0.1)] for i in range(500)]
        nh = [[i * 0.05, 12.34] for i in range(100)]
        ev_ec = [[i, 98.4, 0.42, 0.18] for i in range(1, 11)]
        line_ec = emit_echo_state(
            w_ec, done=2000, of=2000, echo_t_ms=98.42,
            waveform_points=wf, noise_hist_points=nh, ev_echo_rows=ev_ec,
            echo_r95=0.142, echo_g_min=6.31, echo_ev_stat=1.15, echo_p=0.312,
            now=True, strict=True,
        )
        assert line_ec is not None
        self.assertLessEqual(len(line_ec), RING_SAFE_MAX_LINE)
        parsed_ec = parse(line_ec)
        assert parsed_ec is not None
        self.assertEqual(len(parsed_ec[2]["series"]["echo_wave"]), 64)
        self.assertEqual(len(parsed_ec[2]["series"]["echo_noise"]), 64)
        self.assertEqual(len(parsed_ec[2]["series"]["ev_echo"]), 10)
        self.assertTrue(set(parsed_ec[2]["series"]).issubset(RING_SERIES_KEYS))
        self.assertTrue(set(parsed_ec[2]["num"]).issubset(RING_NUM_KEYS))

        # Default strict=False must NEVER crash a running job; increments watch.left_out
        w_soft = Watch("ring", "ring-plant-01", "ed9ef04", out=io.StringIO(), clock=lambda: now[0])
        dropped = emit_planted_state(
            w_soft, done=1, of=10, held_truth=1, last_planted_rows=[[1.0, 2.0]], now=True
        )
        self.assertIsNone(dropped)
        self.assertEqual(w_soft.left_out, 1)
        with self.assertRaises(ValueError):
            emit_planted_state(
                w_soft, done=1, of=10, held_truth=1, last_planted_rows=[[1.0, 2.0]], now=True, strict=True
            )


class TestRingGuards(unittest.TestCase):
    def _full_marks(self) -> dict:
        return {
            "R1": {"gw150914": [0.90, 0.995]},
            "R2": [255, 285],
            "R3": 26,
            "R4": ["shift_cut_minus_5ms", "flip_detector_sign", "contaminate_psd_local_4s_mean", "swap_detector_delay"],
            "R5": 0.25,
            "E1": 180,
            "E2": 274,
            "E3": [30, 70],
        }

    def test_plan_frozen_before_result_positive(self) -> None:
        marks = self._full_marks()
        res = assert_plan_frozen_before_result(
            plan_commit="ed9ef04",
            plan_timestamp_utc="2027-01-02T02:00:00Z",
            result_commit="1a2b3c4",
            result_timestamp_utc="2027-01-02T05:00:00+00:00",
            frozen_marks=marks,
            actual_marks=dict(marks),
        )
        self.assertTrue(res["plan_frozen_verified"])

    def test_plan_frozen_before_result_negative(self) -> None:
        marks = self._full_marks()
        with self.assertRaises(ValueError):
            assert_plan_frozen_before_result(
                plan_commit="ed9ef04", plan_timestamp_utc="2027-01-02T02:00:00Z",
                result_commit="ed9ef04", result_timestamp_utc="2027-01-02T05:00:00Z",
                frozen_marks=marks, actual_marks=marks,
            )
        with self.assertRaises(ValueError):
            assert_plan_frozen_before_result(
                plan_commit="ed9ef04", plan_timestamp_utc="2027-01-02T05:00:00Z",
                result_commit="1a2b3c4", result_timestamp_utc="2027-01-02T02:00:00Z",
                frozen_marks=marks, actual_marks=marks,
            )
        # Invalid calendar date rejected by datetime.fromisoformat
        with self.assertRaises(ValueError):
            assert_plan_frozen_before_result(
                plan_commit="ed9ef04", plan_timestamp_utc="2027-02-30T02:00:00Z",
                result_commit="1a2b3c4", result_timestamp_utc="2027-03-01T02:00:00Z",
                frozen_marks=marks, actual_marks=marks,
            )
        # Missing required mark (E3) must fail closed
        incomplete = {k: v for k, v in marks.items() if k != "E3"}
        with self.assertRaises(ValueError):
            assert_plan_frozen_before_result(
                plan_commit="ed9ef04", plan_timestamp_utc="2027-01-02T02:00:00Z",
                result_commit="1a2b3c4", result_timestamp_utc="2027-01-02T05:00:00Z",
                frozen_marks=incomplete, actual_marks=dict(incomplete),
            )
        mutated = dict(marks, R2=[240, 295])
        with self.assertRaises(ValueError):
            assert_plan_frozen_before_result(
                plan_commit="ed9ef04", plan_timestamp_utc="2027-01-02T02:00:00Z",
                result_commit="1a2b3c4", result_timestamp_utc="2027-01-02T05:00:00Z",
                frozen_marks=marks, actual_marks=mutated,
            )

    def test_blind_box_opening_order_positive(self) -> None:
        order = [e.common_name for e in get_opening_order(include_rehearsal_first=True, exclude_pre_opening=True)]
        indices = assert_blind_box_opening_order(order)
        self.assertEqual(indices[0], 15)
        self.assertEqual(indices[1], 1)
        self.assertEqual(indices[-1], 27)

    def test_blind_box_opening_order_negative(self) -> None:
        # Skipping rehearsal GW150914 fails closed by default (require_rehearsal_first=True)
        with self.assertRaises(ValueError):
            assert_blind_box_opening_order(["GW200224"])
        with self.assertRaises(ValueError):
            assert_blind_box_opening_order(["GW150914", "GW250114"])
        with self.assertRaises(ValueError):
            assert_blind_box_opening_order(["GW150914", "GW250830"])
        with self.assertRaises(ValueError):
            assert_blind_box_opening_order(["GW150914", "GW200129"])

    def test_trap1_joint_covariance_positive(self) -> None:
        acf = [1.0, 0.6, 0.3, 0.1]
        cov = build_joint_toeplitz_covariance(acf, [0, 1], [2, 3])
        res = assert_trap1_joint_covariance(use_joint_covariance=True, cov_matrix=cov, n_pre=2)
        self.assertEqual(res["mode"], "joint_covariance")
        res_ind = assert_trap1_joint_covariance(
            use_joint_covariance=False, planted_coverage_bias=0.01, n_planted_signals=30
        )
        self.assertEqual(res_ind["n_planted_signals"], 30)

    def test_trap1_joint_covariance_negative(self) -> None:
        block_diag = [[1.0, 0.6, 0.0, 0.0], [0.6, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.6], [0.0, 0.0, 0.6, 1.0]]
        with self.assertRaises(ValueError):
            assert_trap1_joint_covariance(use_joint_covariance=True, cov_matrix=block_diag, n_pre=2)
        with self.assertRaises(ValueError):
            assert_trap1_joint_covariance(use_joint_covariance=False, planted_coverage_bias=None, n_planted_signals=30)
        with self.assertRaises(ValueError):
            assert_trap1_joint_covariance(use_joint_covariance=False, planted_coverage_bias=0.005, n_planted_signals=10)
        with self.assertRaises(ValueError):
            assert_trap1_joint_covariance(use_joint_covariance=False, planted_coverage_bias=0.08, n_planted_signals=30)

    def test_trap4_calibration_policy_positive(self) -> None:
        combined = {
            "g_all": [0.7, 1.0, 1.3],
            "g_without_gw250114": [0.6, 0.95, 1.35],
            "g_without_gw250207": [0.7, 1.0, 1.3],
        }
        res = assert_trap4_calibration_policy(
            event_name="GW250207",
            cal_marginalization_enabled=True,
            included_in_primary_sum=False,
            h1_joint_cal_stage2_passed=False,
            detectors_used=("L1", "V1"),
            combined_summary=combined,
        )
        self.assertFalse(res["included_in_primary_sum"])

    def test_trap4_calibration_policy_negative(self) -> None:
        with self.assertRaises(ValueError):
            assert_trap4_calibration_policy(
                event_name="GW150914", cal_marginalization_enabled=False, included_in_primary_sum=True
            )
        with self.assertRaises(ValueError):
            assert_trap4_calibration_policy(
                event_name="GW250207",
                cal_marginalization_enabled=True,
                included_in_primary_sum=True,
                h1_joint_cal_stage2_passed=False,
            )
        # H1 forbidden on GW250207 unless h1_joint_cal_stage2_passed=True
        with self.assertRaises(ValueError):
            assert_trap4_calibration_policy(
                event_name="GW250207",
                cal_marginalization_enabled=True,
                included_in_primary_sum=False,
                h1_joint_cal_stage2_passed=False,
                detectors_used=("H1", "L1", "V1"),
            )
        with self.assertRaises(ValueError):
            assert_trap4_calibration_policy(
                event_name="GW150914",
                cal_marginalization_enabled=True,
                included_in_primary_sum=True,
                combined_summary={"g_all": [0.7, 1.0, 1.3]},
            )

    def test_trap5_multi_detector_noise_guard_positive(self) -> None:
        counts = assert_trap5_noise_exclusion(
            {"H1": [(1000.0, 1016.0), (1200.0, 1216.0)], "L1": [(1000.0, 1016.0)]},
            t_merger_s=1100.0,
        )
        self.assertEqual(counts, {"H1": 2, "L1": 1})

    def test_trap5_multi_detector_noise_guard_negative(self) -> None:
        with self.assertRaises(ValueError):
            assert_trap5_noise_exclusion(
                {"H1": [(1000.0, 1016.0)], "L1": [(1095.0, 1105.0)]},
                t_merger_s=1100.0,
            )

    def test_trap6_fp32_fp64_parity_positive(self) -> None:
        pairs = [(123.450 + 0.002 * (i % 3), 123.450) for i in range(20)]
        res = assert_trap6_fp32_fp64_parity(pairs, gpu_sku="L4", cpu_fp64_noise_precomputed=True)
        self.assertTrue(res["parity_ok"])

    def test_trap6_fp32_fp64_parity_negative(self) -> None:
        pairs = [(123.450 + 0.002 * (i % 3), 123.450) for i in range(20)]
        with self.assertRaises(ValueError):
            assert_trap6_fp32_fp64_parity(pairs[:19], gpu_sku="L4")
        bad_pairs = list(pairs)
        bad_pairs[7] = (123.465, 123.450)
        with self.assertRaises(ValueError):
            assert_trap6_fp32_fp64_parity(bad_pairs, gpu_sku="L4")

    def test_epistemic_pii_spdx_and_copyleft_positive(self) -> None:
        assert_ring_epistemic_ceiling(R9_RING_MAX_EPISTEMIC_GRADE, trust_tier=R9_RING_TRUST_TIER, kernel_authority=0)
        assert_ring_clean_text("Computed (not proved) g interval for 27 GWOSC mergers at grade E3.5.")
        self.assertEqual(
            assert_ring_spdx_clean("CC-BY-4.0", dataset_id="gwosc-o4", target_surface="forge_runtime"),
            "CC_BY_4_RUNTIME_ONLY",
        )
        clean_pkgs = [
            "scipy>=1.14", "h5py>=3.12", "jax>=0.6", "jaxNRSur>=1.0", "jqnm>=0.1",
            "qnm>=0.4", "gwsurrogate>=1.2", "flowMC>=0.6", "numpyro>=0.20",
            "blackjax>=1.2", "gwosc>=0.8", "arviz>=1.0",
        ]
        self.assertEqual(len(assert_no_copyleft_ring_packages(clean_pkgs)), len(clean_pkgs))

    def test_epistemic_pii_spdx_and_copyleft_negative(self) -> None:
        with self.assertRaises(ValueError):
            assert_ring_epistemic_ceiling("E4")
        with self.assertRaises(ValueError):
            assert_ring_epistemic_ceiling("E3.5", kernel_authority=1)
        for bad_txt in (
            "This run proves the area theorem once and for all.",
            "Hawking's area law is confirmed by our script.",
            "No echoes exist anywhere in nature.",
            "This rules out area quantization completely.",
            "Our result disproves general relativity.",
            "This is a kernel-proved empirical bound.",
        ):
            with self.assertRaises(ValueError, msg=bad_txt):
                assert_ring_clean_text(bad_txt)
        with self.assertRaises(ValueError):
            assert_ring_spdx_clean("CC-BY-4.0", dataset_id="gwosc-o4", target_surface="physproof_cc0")
        for bad_pkg in ("lalsuite>=8.0", "pycbc", "gwpy", "ripplegw>=0.5", "ringdown", "surfinBH", "jimgw"):
            with self.assertRaises(ValueError, msg=bad_pkg):
                assert_no_copyleft_ring_packages(["scipy", bad_pkg])

    def test_plan_doc_zero_pii_and_no_banned_claims(self) -> None:
        plan_path = Path(__file__).resolve().parents[1] / "docs/research/2027-01-01_r9_ring_plan.md"
        txt = plan_path.read_text(encoding="utf-8")
        assert_ring_clean_text(txt, context="2027-01-01_r9_ring_plan.md")
        self.assertNotIn("~/.cache/", txt)
        self.assertNotIn("NRSur7dq4Remnant", txt)

    def test_pass_mark_evaluators_positive(self) -> None:
        r1 = evaluate_r1_benchmarks(
            gw150914_p_grow_2tone_0ms=0.97,
            gw150914_p_grow_1tone_3ms=0.95,
            gw250114_mf_det_ci90=(65.0, 71.0),
            gw250114_chif_ci90=(0.55, 0.78),
            gw250114_f220_ci90_hz=(242.0, 252.0),
            gw250114_gamma220_ci90_sinv=(200.0, 250.0),
        )
        self.assertTrue(r1["meets_mark"])
        self.assertTrue(evaluate_r2_coverage(covered=270, total=300)["meets_mark"])
        self.assertTrue(
            evaluate_r2_coverage(covered=180, total=200, fallback_200_declared_before_run=True)["meets_mark"]
        )
        self.assertTrue(evaluate_r3_false_growth(false_growth_95_count=26)["meets_mark"])
        r4 = evaluate_r4_planted_mistakes(
            {
                "shift_cut_minus_5ms": True,
                "flip_detector_sign": True,
                "contaminate_psd_local_4s_mean": True,
                "swap_detector_delay": True,
            }
        )
        self.assertTrue(r4["meets_mark"])
        r5 = evaluate_r5_second_implementation(
            [
                {"event": f"EV{i}", "g_median_primary": 1.0, "g_median_second": 1.05, "g_ci90_lo": 0.6, "g_ci90_hi": 1.4}
                for i in range(5)
            ]
        )
        self.assertTrue(r5["meets_mark"])
        self.assertTrue(evaluate_e1_echo_recovery(detected=180)["meets_mark"])
        self.assertTrue(evaluate_e2_echo_upper_limit(covered=274)["meets_mark"])
        self.assertTrue(evaluate_e3_noise_pvalues(p_lt_005_count=104, total_stretches=2000)["meets_mark"])

    def test_pass_mark_evaluators_negative(self) -> None:
        self.assertFalse(
            evaluate_r1_benchmarks(
                gw150914_p_grow_2tone_0ms=0.70,
                gw150914_p_grow_1tone_3ms=0.95,
            )["meets_mark"]
        )
        self.assertFalse(
            evaluate_r1_benchmarks(
                gw150914_p_grow_2tone_0ms=0.97,
                gw150914_p_grow_1tone_3ms=0.95,
                gw250114_mf_det_ci90=(40.0, 50.0),
                gw250114_chif_ci90=(0.55, 0.78),
            )["meets_mark"]
        )
        self.assertFalse(evaluate_r2_coverage(covered=254, total=300)["meets_mark"])
        with self.assertRaises(ValueError):
            evaluate_r2_coverage(covered=180, total=200, fallback_200_declared_before_run=False)
        self.assertFalse(evaluate_r3_false_growth(false_growth_95_count=27)["meets_mark"])
        self.assertFalse(
            evaluate_r4_planted_mistakes(
                {
                    "shift_cut_minus_5ms": True,
                    "flip_detector_sign": False,
                    "contaminate_psd_local_4s_mean": True,
                    "swap_detector_delay": True,
                }
            )["meets_mark"]
        )
        with self.assertRaises(ValueError):
            evaluate_r4_planted_mistakes({"shift_cut_minus_5ms": True})
        self.assertFalse(
            evaluate_r5_second_implementation(
                [
                    {"event": f"EV{i}", "g_median_primary": 1.0, "g_median_second": 1.35 if i == 0 else 1.02, "g_ci90_lo": 0.6, "g_ci90_hi": 1.4}
                    for i in range(5)
                ]
            )["meets_mark"]
        )
        self.assertFalse(evaluate_e1_echo_recovery(detected=179)["meets_mark"])
        self.assertFalse(evaluate_e2_echo_upper_limit(covered=273)["meets_mark"])
        self.assertFalse(evaluate_e3_noise_pvalues(p_lt_005_count=150, total_stretches=2000)["meets_mark"])
        with self.assertRaises(ValueError):
            evaluate_e3_noise_pvalues(p_lt_005_count=50, total_stretches=1000)


if __name__ == "__main__":
    unittest.main()
