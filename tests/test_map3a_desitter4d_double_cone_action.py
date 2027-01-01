#!/usr/bin/env python3
"""Pure-stdlib unit tests for MAP-3a 4D de Sitter double-cone BD action campaign & guards."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import unittest

from campaigns.map3a_desitter4d_double_cone_action import (
    BD4_ELEM_COEFF,
    DENSITY_LADDER_ND,
    KERNEL_AUTHORITY,
    MAP3A_EPISTEMIC_BANNER,
    MAP3A_EPISTEMIC_CODE,
    MAP3A_PROTOCOL_COMMIT,
    MAP3A_PROTOCOL_PATH,
    PRIMARY_H_TAU_VALUES,
    SCHEMA_MAP3A_RECEIPT,
    Map3aValidationError,
    assert_valid_map3a_receipt,
    compute_preregistered_verdict,
    default_geometry_suite,
    direct_3d_tilted_point_check,
    ds4_delta_g_regularized,
    ds4_g_density,
    ds4_inner_L1,
    ds4_unit_volume,
    ds4_unit_volume_deriv,
    eval_scaled_bd4_action_from_hist,
    exact_double_cone_action_engine1,
    fit_asymptotic_model,
    flat_action_bracket_lean,
    make_double_cone_geometry,
    sample_double_cone_stdlib,
    validate_map3a_receipt,
)
from campaigns.desitter4d_sprinkling_variance import (
    bitparallel_count_intervals_stdlib,
    gauss_legendre_nodes_weights,
)


def _make_clean_synthetic_receipt(
    *,
    shift_curved_frac: float = 0.0,
    diverge_curved: bool = False,
) -> dict:
    """Build a minimal, self-contained synthetic MAP-3a receipt for guard unit tests."""
    suite = default_geometry_suite()
    geoms = {}
    for g in suite:
        rows = []
        for nd in DENSITY_LADDER_ND:
            if diverge_curved and g.name == "ds_H1.0":
                val = g.target_total * (1.0 + 0.01 * math.sqrt(nd / 1e6))
            else:
                target_eff = g.target_total * (1.0 + (shift_curved_frac if g.H > 0.0 else 0.0))
                val = target_eff - 0.5 * math.log(nd) / math.sqrt(nd)
            rows.append(
                {
                    "N_D": nd,
                    "rho": nd / g.volume,
                    "engine1_order48": val,
                    "engine1_order64": val,
                    "engine1_order96": val,
                    "order64_vs_96_rel_diff": 1e-12,
                    "rel_err_to_target": (val - g.target_total) / g.target_total,
                    "abs_rel_err_to_target": abs(val - g.target_total) / g.target_total,
                }
            )
        tail = [(r["N_D"], r["engine1_order64"]) for r in rows if r["N_D"] >= 1e8]
        ext = fit_asymptotic_model(tail, basis="log_sqrt_3param")
        geoms[g.name] = {
            "geometry": g.to_dict(),
            "density_ladder": rows,
            "extrapolation_primary": ext,
        }
    gates = {
        "V1_flat_exact": {"passed": True, "max_rel_err": 1e-14, "threshold": 1e-10},
        "V2_order_convergence": {"passed": True, "max_rel_diff": 1e-12, "threshold": 1e-8},
        "V3_engine2_coord": {
            "passed": True,
            "max_rel_diff_le1e5": 1e-9,
            "max_rel_diff_1e6": 1e-8,
        },
        "V4_gpu_oracle": {"passed": True, "max_int_diff": 0, "max_rel_fp64_diff": 1e-14},
        "V5_gpu_mc": {"passed": True, "max_abs_z": 1.2, "max_high_snr_rel_err": 0.002},
        "V6_scale_chain6": {
            "passed": True,
            "max_scale_cov_rel_diff": 1e-14,
            "max_chain6_tip_rel_diff": 1e-8,
        },
    }
    vinfo = compute_preregistered_verdict(geoms, gates)
    return {
        "schema": SCHEMA_MAP3A_RECEIPT,
        "kernel_authority": 0,
        "epistemic_label": MAP3A_EPISTEMIC_BANNER,
        "epistemic_code": MAP3A_EPISTEMIC_CODE,
        "cloud_cu_spent": 0.0,
        "protocol_doc": MAP3A_PROTOCOL_PATH,
        "protocol_commit": MAP3A_PROTOCOL_COMMIT,
        "seed": 20261231,
        "gates": gates,
        "verdict": vinfo["verdict"],
        "verdict_detail": vinfo,
        "geometries": geoms,
        "nonfinite_count": 0,
    }


class TestMap3aGeometryAndMath(unittest.TestCase):
    def test_exact_geometry_limits_and_first_order_expansion(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)
        g_flat = make_double_cone_geometry("flat", 0.0, 1.0)
        self.assertAlmostEqual(g_flat.volume, 2.0 * math.pi / 3.0, places=14)
        self.assertAlmostEqual(g_flat.waist_area, 4.0 * math.pi, places=14)
        self.assertEqual(g_flat.bulk_eh, 0.0)
        self.assertAlmostEqual(g_flat.target_total, 4.0 * math.pi, places=14)

        # Small-H Taylor check against Machet & Wang (arXiv:2007.13192v2) Eq. 3.26:
        # T(H, tau) = 4 pi tau^2 + (4 pi / 3) H^2 tau^4 + O(H^4 tau^6)
        g_small = make_double_cone_geometry("small", 1e-3, 1.0)
        self.assertAlmostEqual(g_small.target_total, g_small.first_order_total, delta=1e-10)

        # CHAIN-6 diamond: H = 1, p0 = -2, x0 = -1 => sigma = 1/8, A_waist = 4 pi / 9
        g_c6 = make_double_cone_geometry("c6", 1.0, 0.5 * math.log(2.0), p0=-2.0, x0=-1.0)
        self.assertAlmostEqual(g_c6.sigma_d, 0.125, places=14)
        self.assertAlmostEqual(g_c6.waist_area, 4.0 * math.pi / 9.0, places=14)
        self.assertAlmostEqual(g_c6.bulk_eh, 6.0 * g_c6.volume, places=14)

    def test_so41_density_g_integrates_exactly_to_unit_volume(self) -> None:
        gl_x, gl_w = gauss_legendre_nodes_weights(64)
        for sig in (0.0927, 0.125, 0.405, 1.381, 2.278):
            edges = [0.0, sig * 1e-4, sig * 1e-2, sig * 0.1, sig]
            integ = 0.0
            for a, b in zip(edges[:-1], edges[1:]):
                half = 0.5 * (b - a)
                mid = 0.5 * (a + b)
                integ += half * sum(gw * ds4_g_density(mid + half * gx, sig) for gx, gw in zip(gl_x, gl_w))
            vol = ds4_unit_volume(sig)
            self.assertLess(abs(integ - vol) / vol, 1e-13)

    def test_cancellation_free_delta_g_matches_raw_definition(self) -> None:
        for sp in (0.125, 0.405, 1.381, 2.278):
            v0 = ds4_unit_volume(sp)
            sp1 = 1.0 + sp
            a_nh = math.sqrt(6.0 * math.pi) * (sp / sp1) - 3.0 * math.sqrt(v0)
            a0 = 3.0 * ((10.0 / 3.0) * (sp / sp1) + math.log((3.0 * v0 / (2.0 * math.pi)) * ((sp1 / sp) ** 2)))
            for frac in (0.1, 0.4, 0.8):
                s = sp * frac
                vs = ds4_unit_volume(s)
                vp = ds4_unit_volume_deriv(s)
                hf = 3.0 * (math.sqrt(v0 / vs) - math.sqrt(vs / v0) - math.log(v0 / vs))
                raw = ds4_g_density(s, sp) - (hf + a_nh / math.sqrt(vs) + a0) * vp
                reg = ds4_delta_g_regularized(s, sp, v0)
                self.assertLess(abs(raw - reg) / max(1e-12, abs(raw)), 1e-12)

    def test_flat_engine1_matches_lean_flat4d_bracket(self) -> None:
        g_flat = make_double_cone_geometry("flat_H0.0", 0.0, 1.0)
        for nd in (1e2, 1e4, 1e8, 1e12):
            m1 = exact_double_cone_action_engine1(g_flat, nd, order=64)
            m_lean = flat_action_bracket_lean(nd, 1.0, order=96)
            self.assertLess(abs(m1 - m_lean) / m_lean, 1e-10)

    def test_discrete_action_matches_lean_singleton_and_chain_witnesses(self) -> None:
        # Matches causalSetAction4d_singleton_and_chain_witness in FlatFourDimDiamondActionLimit.lean
        # At rho = 1: singleton -> 4/sqrt(6), 2-chain -> 4/sqrt(6), 3-chain -> 10 * 4/sqrt(6)
        self.assertAlmostEqual(eval_scaled_bd4_action_from_hist(1, {}, 1.0, 1.0), BD4_ELEM_COEFF, places=14)
        self.assertAlmostEqual(eval_scaled_bd4_action_from_hist(2, {0: 1}, 1.0, 1.0), BD4_ELEM_COEFF, places=14)
        self.assertAlmostEqual(
            eval_scaled_bd4_action_from_hist(3, {0: 2, 1: 1}, 1.0, 1.0), 10.0 * BD4_ELEM_COEFF, places=14
        )

    def test_direct_3d_tilted_point_matches_engine1_and_stdlib_sampler_in_bounds(self) -> None:
        g1 = make_double_cone_geometry("ds_H1.0", 1.0, 1.0)
        tw = 0.5 * (g1.p0 + g1.x0)
        rw = 0.5 * (g1.x0 - g1.p0)
        chk = direct_3d_tilted_point_check(1.0, g1.p0, tw, 0.5 * rw, 100.0, n_t=20, n_r=20, n_mu=8)
        self.assertLess(chk["vol_rel_diff"], 1e-10)
        self.assertLess(chk["L_rel_diff"], 1e-10)

        # Stdlib sampler produces points strictly inside D and finite action
        rng = random.Random(42)
        for g in (make_double_cone_geometry("flat", 0.0, 1.0), g1):
            pts = sample_double_cone_stdlib(g, 50.0 / g.volume, rng, fixed_n=40)
            self.assertEqual(len(pts), 40)
            for t, x, y, z in pts:
                r = math.sqrt(x * x + y * y + z * z)
                self.assertGreater(t, g.p0)
                self.assertLess(t, g.x0)
                self.assertLess(r, min(t - g.p0, g.x0 - t))
            ref = bitparallel_count_intervals_stdlib(pts, [False] * len(pts))
            val = eval_scaled_bd4_action_from_hist(len(pts), ref["hist_all"], 50.0 / g.volume, eps=1.0)
            self.assertTrue(math.isfinite(val))


class TestMap3aReceiptGuards(unittest.TestCase):
    def test_validate_receipt_accepts_clean_agree_receipt(self) -> None:
        rec = _make_clean_synthetic_receipt()
        self.assertEqual(rec["verdict"], "AGREE")
        self.assertEqual(validate_map3a_receipt(rec), [])
        assert_valid_map3a_receipt(rec)

    def test_verdict_rule_detects_disagree_shifted_and_diverging(self) -> None:
        rec_shift = _make_clean_synthetic_receipt(shift_curved_frac=0.05)
        self.assertEqual(rec_shift["verdict"], "DISAGREE")
        assert_valid_map3a_receipt(rec_shift)

        rec_div = _make_clean_synthetic_receipt(diverge_curved=True)
        self.assertEqual(rec_div["verdict"], "DISAGREE")
        assert_valid_map3a_receipt(rec_div)

    def test_rejects_nonzero_kernel_authority(self) -> None:
        rec = _make_clean_synthetic_receipt()
        rec["kernel_authority"] = 1
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

    def test_rejects_bad_epistemic_label(self) -> None:
        rec = _make_clean_synthetic_receipt()
        rec["epistemic_label"] = "proved in kernel"
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

    def test_rejects_nonzero_cloud_cu(self) -> None:
        rec = _make_clean_synthetic_receipt()
        rec["cloud_cu_spent"] = 1.5
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

    def test_rejects_missing_or_mismatched_protocol_commit(self) -> None:
        rec = _make_clean_synthetic_receipt()
        rec["protocol_commit"] = "deadbeef"
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

    def test_rejects_gate_v1_flat_error_exceeded(self) -> None:
        rec = _make_clean_synthetic_receipt()
        rec["gates"]["V1_flat_exact"]["max_rel_err"] = 1e-6
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

    def test_rejects_gate_v4_oracle_nonzero_int_diff(self) -> None:
        rec = _make_clean_synthetic_receipt()
        rec["gates"]["V4_gpu_oracle"]["max_int_diff"] = 1
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

    def test_rejects_gate_v5_mc_z_exceeded(self) -> None:
        rec = _make_clean_synthetic_receipt()
        rec["gates"]["V5_gpu_mc"]["max_abs_z"] = 4.2
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

    def test_rejects_forged_verdict_mismatch(self) -> None:
        rec = _make_clean_synthetic_receipt(shift_curved_frac=0.05)
        self.assertEqual(rec["verdict"], "DISAGREE")
        rec["verdict"] = "AGREE"
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

    def test_rejects_pii_and_nonfinite(self) -> None:
        rec = _make_clean_synthetic_receipt()
        rec["note"] = "/" + "home" + "/example_user/secret/path"
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec)

        rec2 = _make_clean_synthetic_receipt()
        rec2["gates"]["V1_flat_exact"]["max_rel_err"] = float("nan")
        with self.assertRaises(Map3aValidationError):
            assert_valid_map3a_receipt(rec2)

    def test_committed_raw_output_receipt_valid_when_present(self) -> None:
        raw_p = Path(__file__).resolve().parent.parent / "docs/research/2026-12-31_map3a_double_cone_raw_output.json"
        if raw_p.is_file():
            doc = json.loads(raw_p.read_text(encoding="utf-8"))
            assert_valid_map3a_receipt(doc)


if __name__ == "__main__":
    unittest.main()
