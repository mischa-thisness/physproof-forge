"""Zero-dependency unit tests for Wave 2 campaign modules (C1, C5, C3a, C3b)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from campaigns.c1_nist_bell import (
    DEFAULT_NIST_TAU_DEN,
    DEFAULT_NIST_TAU_NUM,
    MERKLE_CHUNK_BYTES,
    all_lhv_vertices,
    bell16_index,
    biased_setting_corners,
    build_c1_reduction_shell_script,
    compute_sha256_merkle_root,
    evaluate_k1_ville_holdout,
    make_biased_lhv_negative_control_counts,
    make_fair_coin_negative_control_counts,
    optimize_lhv_pef_exact,
    stream_file_sha256_merkle,
    validate_c1_run_role,
    verify_embedded_script_syntax,
    verify_lhv_admissible_pef,
)
from campaigns.c3a_cern_dimuon import (
    DIMUON_MASS_EDGES_GEV,
    analyze_dimuon_histogram_for_c3a,
    build_c3a_colab_shell_script,
    conservative_poisson_lambda_rat,
    count_gross_vitells_upcrossings,
    gross_vitells_global_p_bound,
    poisson_upper_tail_exact_rat,
    validate_c3a_transport,
    validate_c3a_uv_model_scope,
    verify_c3a_embedded_syntax,
)
from campaigns.c3b_hepdata_pyhf import (
    C3B_HEPDATA_RECORD_ID,
    GateG1HumanRequiredError,
    evaluate_histfactory_poisson_cls,
    evaluate_staged_c3b_workspace,
    verify_g1_human_staged_workspace,
)
from campaigns.c5_qpu_shots import (
    C5_QPU_ARCHIVES,
    build_c5_attribution_manifest,
    build_c5_colab_shell_script,
    deduplicate_osiris_job_shots,
    hoeffding_3basis_bell_fidelity_slack,
    hoeffding_slack,
    matrix_bernstein_shadow_slack,
    validate_arm_shot_budget,
    validate_c5_archive_metrics,
    validate_c5_zenodo_record,
    verify_c5_embedded_syntax,
    verify_pauli_diamond_dual_witness,
)


class TestC1NistBell(unittest.TestCase):
    def test_quarantine_blocks_0331_and_forbids_0111_bell_claim(self) -> None:
        cal = validate_c1_run_role("01_11", for_bell_claim=False)
        self.assertEqual(cal["role"], "calibration_only")
        self.assertTrue(cal["w0_excluded"])
        with self.assertRaisesRegex(ValueError, "c1_calibration_quarantine_violation"):
            validate_c1_run_role("01_11", for_bell_claim=True)
        with self.assertRaisesRegex(ValueError, "c1_blocked_training_run"):
            validate_c1_run_role("03_31", for_bell_claim=False)
        with self.assertRaisesRegex(ValueError, "c1_blocked_training_run"):
            validate_c1_run_role("03_31_training", for_bell_claim=True)
        ok = validate_c1_run_role("19_45_nolightconeshift", for_bell_claim=True)
        self.assertEqual(ok["role"], "holdout_test")

    def test_merkle_root_matches_webcrypto_lab_js_spec(self) -> None:
        # Empty file
        self.assertEqual(compute_sha256_merkle_root([]), hashlib.sha256(b"").hexdigest())
        # Single leaf equals raw chunk SHA-256
        c0 = b"nist-bell-chunk-0"
        l0 = hashlib.sha256(c0).digest()
        self.assertEqual(compute_sha256_merkle_root([l0]), l0.hex())
        # Odd 3-leaf tree duplicates trailing leaf (l2 paired with l2)
        l1 = hashlib.sha256(b"chunk-1").digest()
        l2 = hashlib.sha256(b"chunk-2").digest()
        p01 = hashlib.sha256(l0 + l1).digest()
        p22 = hashlib.sha256(l2 + l2).digest()
        expected = hashlib.sha256(p01 + p22).hexdigest()
        self.assertEqual(compute_sha256_merkle_root([l0, l1, l2]), expected)

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "sample.bin"
            fp.write_bytes(c0)
            res = stream_file_sha256_merkle(fp, chunk_bytes=MERKLE_CHUNK_BYTES)
            self.assertEqual(res["total_bytes"], len(c0))
            self.assertEqual(res["chunk_count"], 1)
            self.assertEqual(res["sha256"], l0.hex())
            self.assertEqual(res["merkle_root"], l0.hex())

    def test_lhv_pef_optimization_admissibility_and_fair_coin_negative_control(self) -> None:
        # Synthetic Bell-violating photonic Eberhard counts (eta ~ 75%, strong CH J > 0)
        cal_counts = [0] * 16
        # (x=0,y=0): mostly 00, strong coinc 11 (2000), small singles (600, 600)
        cal_counts[bell16_index(0, 0, 0, 0)] = 24_996_800
        cal_counts[bell16_index(0, 0, 0, 1)] = 600
        cal_counts[bell16_index(0, 0, 1, 0)] = 600
        cal_counts[bell16_index(0, 0, 1, 1)] = 2000
        # (x=0,y=1): small a=1,b=0 (550), coinc (2050)
        cal_counts[bell16_index(0, 1, 0, 0)] = 24_996_800
        cal_counts[bell16_index(0, 1, 0, 1)] = 600
        cal_counts[bell16_index(0, 1, 1, 0)] = 550
        cal_counts[bell16_index(0, 1, 1, 1)] = 2050
        # (x=1,y=0): small a=0,b=1 (550), coinc (2050)
        cal_counts[bell16_index(1, 0, 0, 0)] = 24_996_800
        cal_counts[bell16_index(1, 0, 0, 1)] = 550
        cal_counts[bell16_index(1, 0, 1, 0)] = 600
        cal_counts[bell16_index(1, 0, 1, 1)] = 2050
        # (x=1,y=1): very small coinc (80)
        cal_counts[bell16_index(1, 1, 0, 0)] = 24_994_920
        cal_counts[bell16_index(1, 1, 0, 1)] = 2500
        cal_counts[bell16_index(1, 1, 1, 0)] = 2500
        cal_counts[bell16_index(1, 1, 1, 1)] = 80

        pef = optimize_lhv_pef_exact(
            cal_counts, denom=1_000_000_000, tau_num=DEFAULT_NIST_TAU_NUM, tau_den=DEFAULT_NIST_TAU_DEN
        )
        self.assertTrue(pef["admissible"])
        self.assertEqual(pef["n_corners_checked"], 160)
        self.assertEqual(len(all_lhv_vertices()), 16)
        ok, max_s, lim = verify_lhv_admissible_pef(
            pef["numerators"], pef["denom"], tau_num=DEFAULT_NIST_TAU_NUM, tau_den=DEFAULT_NIST_TAU_DEN
        )
        self.assertTrue(ok)
        self.assertLessEqual(max_s, lim)

        # Holdout with same quantum statistics violates LHV strongly
        ev = evaluate_k1_ville_holdout(
            cal_counts, pef["numerators"], pef["denom"], tau_num=DEFAULT_NIST_TAU_NUM, tau_den=DEFAULT_NIST_TAU_DEN
        )
        self.assertTrue(ev["violates_lhv_1e6"])
        self.assertGreater(ev["log10_wealth_lb"], 20.0)

        # Fair-coin / deterministic LHV negative control MUST NOT violate LHV
        nc = make_fair_coin_negative_control_counts(100_000_000)
        ev_nc = evaluate_k1_ville_holdout(
            nc, pef["numerators"], pef["denom"], tau_num=DEFAULT_NIST_TAU_NUM, tau_den=DEFAULT_NIST_TAU_DEN
        )
        self.assertFalse(ev_nc["violates_lhv_1e3"])
        self.assertLessEqual(ev_nc["log10_wealth_lb"], 0.0)

        # Adversarial biased-setting LHV negative control AT tau=1/2000 MUST NOT gain wealth
        bc = make_biased_lhv_negative_control_counts(
            100_000_000, tau_num=DEFAULT_NIST_TAU_NUM, tau_den=DEFAULT_NIST_TAU_DEN, corner_idx=4, vertex=(1, 1, 1, 1)
        )
        ev_bc = evaluate_k1_ville_holdout(
            bc, pef["numerators"], pef["denom"], tau_num=DEFAULT_NIST_TAU_NUM, tau_den=DEFAULT_NIST_TAU_DEN
        )
        self.assertLessEqual(ev_bc["log10_wealth_lb"], 0.0)

        # Tampered inadmissible PEF (+10% on all entries) MUST be rejected fail-closed
        bad_nums = [int(n * 1.10) + 1 for n in pef["numerators"]]
        ok_bad, _, _ = verify_lhv_admissible_pef(
            bad_nums, pef["denom"], tau_num=DEFAULT_NIST_TAU_NUM, tau_den=DEFAULT_NIST_TAU_DEN
        )
        self.assertFalse(ok_bad)
        with self.assertRaises(ValueError):
            evaluate_k1_ville_holdout(
                cal_counts, bad_nums, pef["denom"], tau_num=DEFAULT_NIST_TAU_NUM, tau_den=DEFAULT_NIST_TAU_DEN
            )

    def test_biased_tau_rejects_tau0_only_pef_and_setting_bias_overflow(self) -> None:
        # Planted tau=0-only PEF: uniform sum = 4*1e9 (passes tau=0), but R(1,0,0,0) > 1e9 fails tau=1/2000!
        tau0_only = [
            999_999_689, 994_048_072, 997_129_622, 1_004_952_632,
            999_999_926, 1_000_466_027, 989_095_367, 1_003_336_095,
            1_000_001_887, 992_178_877, 998_610_561, 1_004_562_178,
            999_998_495, 999_532_394, 1_001_389_821, 987_149_093,
        ]
        ok_u, _, _ = verify_lhv_admissible_pef(tau0_only, 1_000_000_000, tau_num=0, tau_den=1)
        self.assertTrue(ok_u)
        ok_b, mx_b, lim_b = verify_lhv_admissible_pef(tau0_only, 1_000_000_000, tau_num=1, tau_den=2000)
        self.assertFalse(ok_b)
        self.assertGreater(mx_b, lim_b)

        corners, q_den = biased_setting_corners(1, 2000)
        self.assertEqual(len(corners), 10)
        self.assertEqual(q_den, 16_000_000)

        # Empirical setting bias exceeding tau (e.g. 2e-3 > 5e-4) MUST fail closed!
        unit_pef = [1_000_000_000] * 16
        overflow_counts = [0] * 16
        overflow_counts[bell16_index(0, 0, 0, 0)] = 252_000
        overflow_counts[bell16_index(0, 1, 0, 0)] = 252_000
        overflow_counts[bell16_index(1, 0, 0, 0)] = 248_000
        overflow_counts[bell16_index(1, 1, 0, 0)] = 248_000
        with self.assertRaisesRegex(ValueError, "c1_setting_bias_exceeds_tau"):
            evaluate_k1_ville_holdout(
                overflow_counts, unit_pef, 1_000_000_000, tau_num=1, tau_den=2000
            )

    def test_c1_embedded_script_compiles(self) -> None:
        verify_embedded_script_syntax(build_c1_reduction_shell_script())


class TestC5QpuShots(unittest.TestCase):
    def test_spdx_and_pdf_only_blocking(self) -> None:
        self.assertEqual(len(C5_QPU_ARCHIVES), 6)
        for zid in C5_QPU_ARCHIVES:
            rec = validate_c5_zenodo_record(zid, license_spdx="CC-BY-4.0")
            self.assertEqual(rec["zenodo_id"], zid)
        # Blocked NC-ND record (Zenodo 11399276) MUST fail closed
        with self.assertRaisesRegex(ValueError, "c5_spdx_hard_blocked"):
            validate_c5_zenodo_record(11399276, license_spdx="CC-BY-NC-ND-4.0")
        # Blocked PDF-only record (Zenodo 23298119) MUST fail closed
        with self.assertRaisesRegex(ValueError, "c5_pdf_only_record_blocked"):
            validate_c5_zenodo_record(23298119, license_spdx="CC-BY-4.0")

    def test_finite_shot_slack_and_dual_sdp_witness(self) -> None:
        eps_h = hoeffding_slack(10_000, delta=1e-4)
        self.assertGreater(eps_h, 0.02)
        self.assertLess(eps_h, 0.03)
        eps_mb = matrix_bernstein_shadow_slack(100_000, dim=2, delta=1e-4)
        self.assertGreater(eps_mb, 0.05)

        # Feasible dual witness: p_err = 120/10000, z_diag = 150/10000
        w_ok = verify_pauli_diamond_dual_witness(120, 10_000, 150, 10_000)
        self.assertTrue(w_ok["dual_feasible"])
        self.assertEqual(w_ok["diamond_upper_bound"], [3, 100])
        # Planted negative control: infeasible dual z_diag < p_err MUST fail
        w_bad = verify_pauli_diamond_dual_witness(120, 10_000, 119, 10_000)
        self.assertFalse(w_bad["dual_feasible"])

    def test_c5_attribution_and_embedded_script_compiles(self) -> None:
        verify_c5_embedded_syntax(build_c5_colab_shell_script())
        attr = build_c5_attribution_manifest({})
        self.assertTrue(attr["zero_bundled_raw_data"])
        self.assertEqual(len(attr["archives"]), 6)

    def test_shot_deduplication_and_zero_sample_vacuity_fail_closed(self) -> None:
        # Exact 3-basis Bell-fidelity Hoeffding slack for M=6144 shots/basis (18,432 Arm A shots)
        eps_3b = hoeffding_3basis_bell_fidelity_slack(6144, delta=1e-4)
        self.assertGreater(eps_3b, 0.0245)
        self.assertLess(eps_3b, 0.0247)

        # Duplicate receipt/ledger/results files sharing job_id MUST deduplicate strictly
        dedup = deduplicate_osiris_job_shots([
            {"job_id": "job_hp002", "file": "block_44_ledger_receipt.json", "total_physical_shots": 73728},
            {"job_id": "job_hp002", "file": "job_receipt_hp002.json", "total_physical_shots": 73728},
            {"job_id": "job_hp002", "file": "physical_hp002_results.json", "total_physical_shots": 73728},
        ])
        self.assertEqual(dedup["unique_job_count"], 1)
        self.assertEqual(dedup["unique_total_physical_shots"], 73728)
        self.assertEqual(len(dedup["duplicate_receipt_files_excluded"]), 2)

        # Valid Arm A budget passes; inflated cross-receipt pooled shots MUST fail closed!
        validate_arm_shot_budget(
            claimed_arm_shots=18432, shots_per_basis=6144, n_bases=3, parent_job_total_shots=73728
        )
        with self.assertRaisesRegex(ValueError, "c5_duplicate_job_shot_pooling"):
            validate_arm_shot_budget(
                claimed_arm_shots=632832, shots_per_basis=210944, n_bases=3, parent_job_total_shots=73728
            )

        # Zero-sample vacuity on 23683180 (min_eig=1.0 / choi_psd=True from 0 shots) MUST fail closed!
        with self.assertRaisesRegex(ValueError, "c5_zero_sample_choi_psd_vacuity"):
            validate_c5_archive_metrics(
                23683180,
                {
                    "status": "checksum_verified_only",
                    "n_shots_sampled": 0,
                    "min_eig_observed": 1.0,
                    "choi_psd_within_slack": True,
                },
            )
        # Honest checksum_verified_only with null metrics passes!
        validate_c5_archive_metrics(
            23683180,
            {
                "status": "checksum_verified_only",
                "n_shots_sampled": 0,
                "min_eig_observed": None,
                "choi_psd_within_slack": None,
            },
        )
        # Zero-syndrome vacuity on 20768087 MUST fail closed!
        with self.assertRaisesRegex(ValueError, "c5_zero_sample_syndrome_vacuity"):
            validate_c5_archive_metrics(
                20768087,
                {
                    "status": "checksum_verified_only",
                    "n_syndrome_bits": 0,
                    "mean_defect_rate": 0.0,
                    "diamond_upper_with_slack": 0.098343,
                },
            )


class TestC3aAndC3bCollider(unittest.TestCase):
    def test_c3a_transport_and_uv_model_boundaries(self) -> None:
        validate_c3a_transport("xrdcp_root")
        with self.assertRaisesRegex(ValueError, "c3a_http_range_banned"):
            validate_c3a_transport("uproot_http_range")
        with self.assertRaisesRegex(ValueError, "c3a_http_range_banned"):
            validate_c3a_transport("https_range")
        self.assertEqual(validate_c3a_uv_model_scope("u1_b_minus_l", background_free=True), "TESTABLE_E4")
        self.assertEqual(
            validate_c3a_uv_model_scope("u1_b_minus_l", background_free=False),
            "TESTABLE_E35_OFFKERNEL_BG_FIT",
        )
        self.assertEqual(validate_c3a_uv_model_scope("u1_lmu_ltau"), "HOLD")

    def test_c3a_conservative_floor_and_e4_vs_e35_scope_split(self) -> None:
        # 23.789 MUST floor to 2378/100 (NEVER round up to 2379/100, which is anti-conservative!)
        num_f, den_f = conservative_poisson_lambda_rat(23.789, den=100)
        self.assertEqual((num_f, den_f), (2378, 100))
        self.assertLessEqual(num_f / den_f, 23.789)
        p_floor = poisson_upper_tail_exact_rat(18, 2378, 100)["p_le_n_obs_upper"]
        p_round = poisson_upper_tail_exact_rat(18, 2379, 100)["p_le_n_obs_upper"]
        self.assertGreater(p_floor, p_round)

        n_bins = len(DIMUON_MASS_EDGES_GEV) - 1
        synthetic_counts = [
            10_000 if DIMUON_MASS_EDGES_GEV[i] < 120 else max(0, int(5000 / ((DIMUON_MASS_EDGES_GEV[i] / 150.0) ** 3)))
            for i in range(n_bins)
        ]
        cert = analyze_dimuon_histogram_for_c3a(
            mass_edges_gev=DIMUON_MASS_EDGES_GEV,
            counts=synthetic_counts,
            total_events_scanned=1_000_000,
            total_dimuon_pairs=sum(synthetic_counts),
            files_processed=57,
            total_bytes_streamed=88_250_000_000,
        )
        for bg_free in cert["background_free_u1_b_minus_l_exclusions"]:
            self.assertEqual(bg_free["scope_status"], "TESTABLE_E4")
            self.assertEqual(bg_free["limit_kind"], "observed")
            self.assertEqual(bg_free["etier"], 4)
            self.assertTrue(bg_free["kernel_replayable"])
        for dy_fit in cert["u1_b_minus_l_exclusions"]:
            self.assertEqual(dy_fit["scope_status"], "TESTABLE_E35_OFFKERNEL_BG_FIT")
            self.assertEqual(dy_fit["limit_kind"], "observed")
            self.assertEqual(dy_fit["expected_limit_asimov"]["limit_kind"], "expected_asimov_b_only")
            self.assertEqual(dy_fit["etier"], 5)
            self.assertFalse(dy_fit["kernel_replayable"])

    def test_c3a_gross_vitells_and_poisson_rational_tail(self) -> None:
        profile = [0.1, 1.5, 0.2, 2.3, 0.4, 3.8, 0.1]
        n_up = count_gross_vitells_upcrossings(profile, u0=1.0)
        self.assertEqual(n_up, 3)
        lee = gross_vitells_global_p_bound(u_max=3.8, u0=1.0, n_upcrossings=n_up)
        self.assertTrue(lee["no_global_5sigma_excess"])
        self.assertGreater(lee["p_global_upper"], lee["p_local"])

        # Exact rational Poisson tail: n_obs=2 when lambda=12.0 -> strongly excluded (< 0.05)
        pois = poisson_upper_tail_exact_rat(2, 1200, 100)
        self.assertTrue(pois["excluded_95cl_poisson"])
        self.assertLess(pois["p_le_n_obs_upper"], 0.002)

        # Full histogram synthesis smoke test
        n_bins = len(DIMUON_MASS_EDGES_GEV) - 1
        synthetic_counts = [10_000 if DIMUON_MASS_EDGES_GEV[i] < 120 else max(1, int(5000 / ((DIMUON_MASS_EDGES_GEV[i] / 150.0) ** 3))) for i in range(n_bins)]
        cert = analyze_dimuon_histogram_for_c3a(
            mass_edges_gev=DIMUON_MASS_EDGES_GEV,
            counts=synthetic_counts,
            total_events_scanned=1_000_000,
            total_dimuon_pairs=sum(synthetic_counts),
            files_processed=57,
            total_bytes_streamed=88_250_000_000,
        )
        with self.assertRaisesRegex(ValueError, "c3a_incomplete_read: 5 of 57"):
            analyze_dimuon_histogram_for_c3a(
                mass_edges_gev=DIMUON_MASS_EDGES_GEV,
                counts=[c * 5 // 57 for c in synthetic_counts],
                total_events_scanned=90_000,
                total_dimuon_pairs=sum(synthetic_counts) * 5 // 57,
                files_processed=5,
                total_bytes_streamed=7_700_000_000,
            )
        self.assertEqual(cert["u1_lmu_ltau_policy"]["scope_status"], "HOLD")
        self.assertEqual(cert["etier"], 4)
        verify_c3a_embedded_syntax(
            build_c3a_colab_shell_script(
                file_entries=[{"uri": "root://eospublic.cern.ch//eos/opendata/cms/sample.root", "size": 100}]
            )
        )

    def test_c3b_uses_only_the_signal_of_the_requested_model(self) -> None:
        def evaluate(*samples: tuple[str, float]) -> dict:
            with tempfile.TemporaryDirectory() as td:
                ws, attr = Path(td) / "ws.json", Path(td) / "ATTRIBUTION.json"
                ws.write_text(json.dumps({
                    "channels": [{"name": "sr", "samples": [{"name": n, "data": [v]} for n, v in samples]}],
                    "observations": [{"name": "sr", "data": [20]}],
                }), encoding="utf-8")
                attr.write_text(json.dumps({"record_id": C3B_HEPDATA_RECORD_ID, "license_spdx": "CC-BY-4.0"}), encoding="utf-8")
                return evaluate_staged_c3b_workspace(
                    ws, expected_sha256=hashlib.sha256(ws.read_bytes()).hexdigest(), attribution_path=attr,
                    model_id="scalar_lq_s3",
                )["cls_result"]

        bkg, scalar, vector = ("bkg_dy", 20.0), ("sig_scalar_lq_s3_5tev", 3.0), ("sig_vector_lq_u1_5tev", 40.0)
        both = evaluate(bkg, scalar, vector)
        self.assertEqual(both, evaluate(bkg, scalar))
        self.assertEqual((both["total_signal"], both["total_background"]), (3.0, 20.0))
        self.assertFalse(both["excluded_95cl"])
        for samples in ((bkg, vector), (bkg, scalar, ("sig_scalar_lq_s3_2tev", 9.0))):
            with self.assertRaisesRegex(ValueError, "c3b_signal_ambiguous"):
                evaluate(*samples)

    def test_c3b_g1_human_gate_and_cls_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_ws = Path(td) / "ins2904423.json"
            attr_p = Path(td) / "ATTRIBUTION.json"
            with self.assertRaises(GateG1HumanRequiredError):
                verify_g1_human_staged_workspace(
                    missing_ws,
                    expected_sha256="0" * 64,
                    attribution_path=attr_p,
                )
            # Stage valid synthetic HistFactory workspace + ATTRIBUTION.json
            ws_doc = {
                "channels": [
                    {
                        "name": "high_mass_dimuon",
                        "samples": [
                            {"name": "bkg_dy", "data": [12.0, 4.0, 1.5]},
                            {"name": "sig_scalar_lq_s3_5tev", "data": [6.0, 5.0, 4.0]},
                        ],
                    }
                ],
                "observations": [{"name": "high_mass_dimuon", "data": [11, 4, 1]}],
            }
            raw_bytes = json.dumps(ws_doc).encode("utf-8")
            missing_ws.write_bytes(raw_bytes)
            sha = hashlib.sha256(raw_bytes).hexdigest()
            attr_p.write_text(json.dumps({"record_id": C3B_HEPDATA_RECORD_ID, "license_spdx": "CC-BY-4.0"}), encoding="utf-8")

            res = evaluate_staged_c3b_workspace(
                missing_ws,
                expected_sha256=sha,
                attribution_path=attr_p,
                model_id="scalar_lq_s3",
            )
            self.assertTrue(res["gate_g1_human"]["zero_turnstile_bypass"])
            self.assertTrue(res["cls_result"]["excluded_95cl"])
            self.assertEqual(res["cls_result"]["u1_lmu_ltau_status"], "HOLD")

            # u1_lmu_ltau MUST fail closed on C3b too
            with self.assertRaisesRegex(ValueError, "c3b_model_on_hold"):
                evaluate_histfactory_poisson_cls(
                    model_id="u1_lmu_ltau",
                    observed=[10],
                    background=[10.0],
                    signal=[5.0],
                )

            # Cowan eq. (16)/(62)/(66) one-sided profile LLR across all 3 n_i regimes:
            # 1) b < n < b+s (0 < mu_hat < 1): exact 2*(b + s - n + n*ln(n/(b+s)))
            r_mid = evaluate_histfactory_poisson_cls(
                model_id="vector_lq_u1", observed=[13], background=[10.0], signal=[6.0]
            )
            import math
            expected_q_mid = 2.0 * (16.0 - 13.0 + 13.0 * math.log(13.0 / 16.0))
            self.assertAlmostEqual(r_mid["q_obs"], expected_q_mid, places=5)
            self.assertAlmostEqual(r_mid["mu_hat_clamped"], 0.5, places=5)
            # 2) n >= b + s (mu_hat >= 1): q_obs == 0
            r_up = evaluate_histfactory_poisson_cls(
                model_id="vector_lq_u1", observed=[20], background=[10.0], signal=[6.0]
            )
            self.assertEqual(r_up["q_obs"], 0.0)
            self.assertFalse(r_up["excluded_95cl"])
            # 3) n < b (downward fluctuation, mu_hat clamped at 0 -> Cowan eq. 66 branch)
            r_down = evaluate_histfactory_poisson_cls(
                model_id="vector_lq_u1", observed=[4], background=[10.0], signal=[6.0]
            )
            self.assertEqual(r_down["mu_hat_clamped"], 0.0)
            self.assertGreater(r_down["q_obs"], r_down["q_asimov"])
            self.assertTrue(r_down["excluded_95cl"])


if __name__ == "__main__":
    unittest.main()
