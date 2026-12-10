"""Zero-dependency unit tests for wave2/uv_models.py (UV templates, anomalies, emitter & PPLE shard)."""
from __future__ import annotations

import struct
import unittest

from wave2.grammar import (
    PDG2026_NNU_1E4,
    WP25_MUON_RESIDUAL_1E12,
    PositivitySpec,
    TheoryCertSpec,
    check_anomalies,
    check_contract,
    check_positivity,
    refuted_outside_nsigma,
)
from wave2.uv_models import (
    ALL_UV_TEMPLATES,
    ANOMALOUS_U1_BL_NO_NUR_SPECTRUM,
    TEMPLATE_SCALAR_LQ_S3,
    TEMPLATE_U1_B_MINUS_L,
    TEMPLATE_U1_LMU_LTAU,
    TEMPLATE_VECTOR_LQ_U1,
    PpleShardNode,
    build_uv_cert_controls,
    build_wp20_light_lmu_ltau_mutant,
    check_extended_anomalies,
    encode_pple_v1_shard,
    get_uv_template,
    render_uv_theory_cert_lean,
    validate_pple_v1_shard_bytes,
    vector_zprime_amu_loop_function,
)


class TestUvModelTemplates(unittest.TestCase):
    def test_all_four_uv_templates_are_strictly_anomaly_free(self) -> None:
        self.assertEqual(len(ALL_UV_TEMPLATES), 4)
        for tmpl in ALL_UV_TEMPLATES:
            res = check_extended_anomalies(tmpl.fermion_spectrum)
            self.assertTrue(res["all_ok"], f"{tmpl.model_id} failed anomaly audit: {res}")
            self.assertTrue(check_anomalies(tmpl.contract_fermions))

    def test_u1_b_minus_l_without_right_handed_neutrinos_is_anomalous(self) -> None:
        res = check_extended_anomalies(ANOMALOUS_U1_BL_NO_NUR_SPECTRUM)
        self.assertTrue(res["sm_anomalies_ok"])
        self.assertFalse(res["u1_prime_anomalies_ok"])
        self.assertFalse(res["all_ok"])
        # Exact 3-gen anomaly sums in 6*Q' units: -3 * 6^3 = -648, -3 * 6 = -18
        self.assertEqual(res["u1p_cubic"], -648)
        self.assertEqual(res["grav_sq_u1p"], -18)

    def test_exact_sm_null_limit_and_sign_symmetry(self) -> None:
        for tmpl in ALL_UV_TEMPLATES:
            p0 = tmpl.eval_point(0.0, 3.0)
            self.assertEqual(p0.wet_4d, (0.0, 0.0, 0.0, 0.0))
            self.assertEqual(p0.pyhf_mu_signal, 0.0)
            self.assertEqual(p0.delta_amu_1e11, 0.0)
            self.assertEqual(p0.n_nu, 3.0)
            self.assertEqual(p0.positivity, PositivitySpec(0, 0, 0, 0))

            p_neg = tmpl.eval_point(-0.25, 3.0)
            p_pos = tmpl.eval_point(+0.25, 3.0)
            # Off-diagonal WET flavor matching is odd in sign(g_eff); diagonal obs are even
            self.assertAlmostEqual(p_neg.wet_4d[0], -p_pos.wet_4d[0], places=12)
            self.assertAlmostEqual(p_neg.wet_4d[1], -p_pos.wet_4d[1], places=12)
            self.assertAlmostEqual(p_neg.pyhf_mu_signal, p_pos.pyhf_mu_signal, places=12)
            self.assertAlmostEqual(p_neg.delta_amu_1e11, p_pos.delta_amu_1e11, places=12)
            self.assertAlmostEqual(p_neg.n_nu, p_pos.n_nu, places=12)
            self.assertEqual(p_neg.positivity, p_pos.positivity)
            self.assertTrue(check_positivity(p_neg.positivity))

    def test_tree_level_wet_matching_and_lhc_hierarchy(self) -> None:
        p_lmu = TEMPLATE_U1_LMU_LTAU.eval_point(-0.25, 3.0)
        p_bl = TEMPLATE_U1_B_MINUS_L.eval_point(-0.25, 3.0)
        p_s3 = TEMPLATE_SCALAR_LQ_S3.eval_point(-0.25, 3.0)
        p_u1 = TEMPLATE_VECTOR_LQ_U1.eval_point(-0.25, 3.0)

        # Z' models: purely vector muon (C10 == 0, C9 < 0 for g < 0)
        self.assertLess(p_lmu.wet_4d[0], 0.0)
        self.assertEqual(p_lmu.wet_4d[1], 0.0)
        self.assertEqual(p_lmu.wet_4d[2], 0.0)
        self.assertEqual(p_lmu.wet_4d[3], 0.0)
        self.assertLess(p_bl.wet_4d[0], 0.0)
        self.assertEqual(p_bl.wet_4d[1], 0.0)

        # Leptoquarks S_3 and U_1: exact C9 == -C10 tree-level matching
        self.assertLess(p_s3.wet_4d[0], 0.0)
        self.assertAlmostEqual(p_s3.wet_4d[0], -p_s3.wet_4d[1], places=12)
        self.assertLess(p_u1.wet_4d[0], 0.0)
        self.assertAlmostEqual(p_u1.wet_4d[0], -p_u1.wet_4d[1], places=12)

        # LHC high-pT dilepton contact yield hierarchy: valence B-L >> spin-1 U1 > spin-0 S3 > sea Lmu-Ltau
        self.assertGreater(p_bl.pyhf_mu_signal, p_u1.pyhf_mu_signal)
        self.assertGreater(p_u1.pyhf_mu_signal, p_s3.pyhf_mu_signal)
        self.assertGreater(p_s3.pyhf_mu_signal, p_lmu.pyhf_mu_signal)

        # 1-loop Muon g-2 signs: vector Z' and spin-1 U1 positive, purely LH scalar S3 negative
        self.assertGreater(p_lmu.delta_amu_1e11, 0.0)
        self.assertGreater(p_bl.delta_amu_1e11, 0.0)
        self.assertGreater(p_u1.delta_amu_1e11, 0.0)
        self.assertLess(p_s3.delta_amu_1e11, 0.0)

        # All multi-TeV benchmarks pass Contract.lean mirror check_contract
        for tmpl in ALL_UV_TEMPLATES:
            spec = tmpl.to_theory_cert_spec(f"Test_{tmpl.model_id}", -0.25, 3.0)
            self.assertTrue(check_contract(spec), f"{tmpl.model_id} multi-TeV failed check_contract")

    def test_leveille_loop_integral_asymptotic_continuity(self) -> None:
        # Compare quadrature at r=450 against asymptotic 2/(3 r^2)
        f_quad = vector_zprime_amu_loop_function(450.0)
        f_asym = 2.0 / (3.0 * 450.0 * 450.0)
        self.assertAlmostEqual(f_quad / f_asym, 1.0, places=3)

        # Light 100 MeV L_mu-L_tau WP20 mutant calibration
        g_wp20, pred_wp20 = build_wp20_light_lmu_ltau_mutant(m_zprime_gev=0.10, target_delta_amu_1e11=249.0)
        self.assertGreater(g_wp20, 1e-4)
        self.assertLess(g_wp20, 1e-2)
        self.assertEqual(pred_wp20.muon_delta_amu_1e12, 2490)
        self.assertTrue(refuted_outside_nsigma(pred_wp20.muon_delta_amu_1e12, WP25_MUON_RESIDUAL_1E12, 3))

    def test_cert2_controls_and_lean_emitter_hygiene(self) -> None:
        cand, mutants, diag = build_uv_cert_controls(
            theory_id="UvZPrimeLeptoquark",
            candidate_template=get_uv_template("u1_lmu_ltau"),
            candidate_g_eff=-0.25,
            candidate_m_tev=3.5,
        )
        self.assertTrue(check_contract(cand))
        self.assertEqual(len(mutants), 4)
        for m_name, m_spec in mutants:
            self.assertFalse(check_contract(m_spec), f"Mutant {m_name} unexpectedly passed!")
        self.assertTrue(diag["u1_bl_without_nur_rejected"])
        self.assertTrue(diag["mutant_light_lmu_ltau_wp20_refuted_gt_3sigma"])
        self.assertTrue(diag["mutant_light_dirac_nur_refuted_gt_3sigma"])
        self.assertTrue(refuted_outside_nsigma(32500, PDG2026_NNU_1E4, 3))

        lean_src = render_uv_theory_cert_lean("UvZPrimeLeptoquark", cand, mutants)
        self.assertIn("import PhysProof.Targets.TheoryCerts.Contract", lean_src)
        self.assertNotIn("import Mathlib", lean_src)
        self.assertNotIn("native_decide", lean_src)
        self.assertNotIn("sorry", lean_src)
        self.assertNotIn("grind", lean_src)
        self.assertNotIn("/--", lean_src)
        self.assertIn("mutantLightLmuLtauWp20_refuted_gt_3sigma_wp25", lean_src)
        self.assertIn("mutantLightDiracNuRNnu_refuted_gt_3sigma_pdg26", lean_src)
        self.assertIn("assert_pure_kernel cert_bundle_all_controls_pass", lean_src)
        doc_lines = [ln for ln in lean_src.splitlines() if ln.startswith("/-!")]
        self.assertEqual(len(doc_lines), 1)
        self.assertLessEqual(len(doc_lines[0]), 100)

        # Emitter must refuse a passing mutant
        with self.assertRaises(ValueError):
            render_uv_theory_cert_lean("UvZPrimeLeptoquark", cand, [("badMutant", cand), mutants[0]])

    def test_pple_v1_epoch_shard_roundtrip_and_tamper_detection(self) -> None:
        nodes = [
            PpleShardNode(
                episode_id=1,
                node_id=0,
                parent_node_id=0xFFFFFFFF,
                summary="root: uv-sweep",
                status_flags=1,
                score=0.0,
                elapsed_ms=10,
                digest_prefix=b"\x11" * 16,
            ),
            PpleShardNode(
                episode_id=2,
                node_id=1,
                parent_node_id=0,
                summary="uv:u1_lmu_ltau survived",
                status_flags=3,
                score=1.25,
                elapsed_ms=250,
                digest_prefix=b"\x22" * 16,
            ),
        ]
        raw, digest = encode_pple_v1_shard(epoch_id=1, nodes=nodes)
        self.assertEqual(len(digest), 64)
        ok, errs = validate_pple_v1_shard_bytes(raw)
        self.assertTrue(ok, f"Valid shard failed validation: {errs}")

        # Tamper payload -> CRC32 must fail
        tampered = bytearray(raw)
        tampered[40] ^= 0xFF
        ok_t, errs_t = validate_pple_v1_shard_bytes(bytes(tampered))
        self.assertFalse(ok_t)
        self.assertTrue(any("CRC32" in e for e in errs_t))

        # Bad kind -> must fail
        bad_kind = bytearray(raw)
        struct.pack_into("<H", bad_kind, 6, 0)
        ok_k, _ = validate_pple_v1_shard_bytes(bytes(bad_kind))
        self.assertFalse(ok_k)

        # Forged header shard_sha256 with recomputed CRC32 must fail closed with code=10
        import zlib

        forged_shard = bytearray(raw[:-4])
        forged_shard[32:64] = b"\xbb" * 32
        forged_shard.extend(struct.pack("<I", zlib.crc32(bytes(forged_shard)) & 0xFFFFFFFF))
        ok_sd, errs_sd = validate_pple_v1_shard_bytes(bytes(forged_shard))
        self.assertFalse(ok_sd)
        self.assertTrue(any("code=10" in e for e in errs_sd), errs_sd)

        # PII in summary must be blocked at encode time
        pii_node = PpleShardNode(
            episode_id=1,
            node_id=0,
            parent_node_id=0xFFFFFFFF,
            summary="leak C:\\Users\\ExampleUser\\secret.txt",
            status_flags=1,
            score=0.0,
            elapsed_ms=1,
            digest_prefix=b"\x00" * 16,
        )
        with self.assertRaises(ValueError):
            encode_pple_v1_shard(epoch_id=1, nodes=[pii_node])


if __name__ == "__main__":
    unittest.main()
