#!/usr/bin/env python3
"""Unit tests for campaigns/r8_area_breakers.py (Round 8 AREA-2 suite).

Pure-stdlib tests run cleanly under bare Python >= 3.10 (zero third-party deps);
numerical cross-checks run automatically when `numpy`, `scipy`, and `mpmath`
are installed (e.g., `venv-gpu8`).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import unittest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from campaigns import r8_area_breakers as ab
from campaigns import r8_area_instrument as r8

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_MPMATH = importlib.util.find_spec("mpmath") is not None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_RECEIPT_PATH = os.path.join(REPO_ROOT, "campaigns", "receipts", "r8_area_breakers_raw.json")


def _build_minimal_valid_receipt() -> dict:
    """Construct a minimal pure-stdlib receipt satisfying validate_breakers_receipt."""
    fams = {}
    for key, hmap in ab.FAMILY_HYPOTHESIS_MAP.items():
        fams[key] = {
            "hypothesis_mapping": copy.deepcopy(hmap),
            "primary_verdict": "growth seen up to size 16",
            "primary_empirical_label": "growth seen up to size 16",
        }
    nc_ok = {
        "a2_ln_L": {
            "breaks_area_rule": False,
            "verdict": "no growth above area seen up to size 16",
            "empirical_label": "no growth above area seen up to size 16",
        },
        "a2_linear_L": {
            "breaks_area_rule": False,
            "verdict": "no growth above area seen up to size 16",
            "empirical_label": "no growth above area seen up to size 16",
        },
    }
    spots = {f"spot_{i}": {"dps": 50, "rel_diff": 1e-14} for i in range(11)}
    return {
        "schema": ab.BREAKER_SCHEMA_VERSION,
        "kernel_authority": 0,
        "epistemic_label": "computed_not_proved",
        "plan_commit": ab.PLAN_COMMIT,
        "field_glossary": copy.deepcopy(ab.RECEIPT_FIELD_GLOSSARY),
        "assumption_mapping_status": ab.ASSUMPTION_MAPPING_STATUS,
        "a1_reference_disclosure": copy.deepcopy(ab.A1_REFERENCE_DISCLOSURE),
        "mode": "unit_test",
        "negative_controls": {
            "nc1_3d_massless_boson_cubes": copy.deepcopy(nc_ok),
            "nc2_2d_gapped_boson_m1p0": copy.deepcopy(nc_ok),
            "nc3_1d_gapped_fermion_m0p5": copy.deepcopy(nc_ok),
        },
        "families": fams,
        "mpmath_spot_checks": spots,
        "max_mpmath_rel_diff": 1e-14,
    }


class TestR8AreaBreakersStdlib(unittest.TestCase):
    """Pure-stdlib tests (must pass with zero third-party packages)."""

    def test_epistemic_constants_and_plan_commit(self) -> None:
        self.assertEqual(ab.BREAKER_SCHEMA_VERSION, "physproof-r8-area-breakers/v1")
        self.assertEqual(ab.PLAN_COMMIT, "2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11")
        self.assertEqual(ab.KERNEL_AUTHORITY, 0)
        self.assertEqual(ab.EPISTEMIC_LABEL, "computed_not_proved")

    def test_hypothesis_map_covers_all_eight_families_precisely(self) -> None:
        self.assertEqual(len(ab.FAMILY_HYPOTHESIS_MAP), 8)
        ids = sorted(v["family_id"] for v in ab.FAMILY_HYPOTHESIS_MAP.values())
        self.assertEqual(ids, [1, 2, 3, 4, 5, 6, 7, 8])
        for key, entry in ab.FAMILY_HYPOTHESIS_MAP.items():
            self.assertEqual(entry["lean_theorem"], "PhysProof.Gravity.OneSurfaceFactor.entropy_has_factor")
            self.assertEqual(entry["mapping_status"], ab.ASSUMPTION_MAPPING_STATUS)
            self.assertTrue(entry["failing_hypotheses"], msg=f"{key} missing failing_hypotheses")
            self.assertTrue(entry["preserved_hypotheses"], msg=f"{key} missing preserved_hypotheses")
            self.assertTrue(entry["mechanism"], msg=f"{key} missing mechanism")
            self.assertTrue(entry["three_d_embedding_note"], msg=f"{key} missing 3D note")

        # Verify A1 Run-2 vs Run-4 disclosure and honest finite-size empirical labels
        disc = ab.A1_REFERENCE_DISCLOSURE["check3_2d_fermion_half_filling_disclosure"]
        self.assertAlmostEqual(disc["run2_2term_L_ge_24_rel_err"], 0.03039, places=5)
        self.assertAlmostEqual(disc["run4_2term_L_ge_32_rel_err"], 0.02603, places=5)
        self.assertEqual(
            ab.empirical_a2_label({"breaks_area_rule": True, "max_size": 128}),
            "growth seen up to size 128",
        )
        self.assertEqual(
            ab.empirical_a2_label({"breaks_area_rule": False, "max_size": 16}),
            "no growth above area seen up to size 16",
        )

        # Spot-check exact key Lean assumption mappings
        self.assertTrue(
            any("ShareFadesAcross" in h for h in ab.FAMILY_HYPOTHESIS_MAP["family_1_fermi_surface"]["failing_hypotheses"])
        )
        self.assertTrue(
            any("IsBlockEntropy.shift" in h for h in ab.FAMILY_HYPOTHESIS_MAP["family_2_rainbow_chain"]["failing_hypotheses"])
        )
        self.assertTrue(
            any("IsCellEntropyUpTo.bending" in h for h in ab.FAMILY_HYPOTHESIS_MAP["family_4_long_range"]["failing_hypotheses"])
        )
        self.assertTrue(
            any("IsCellEntropyUpTo.cell_le" in h for h in ab.FAMILY_HYPOTHESIS_MAP["family_5_thermal_states"]["failing_hypotheses"])
        )
        self.assertTrue(
            any("IsCellEntropyUpTo.bending" in h for h in ab.FAMILY_HYPOTHESIS_MAP["family_6_global_quench"]["preserved_hypotheses"])
        )

    def test_table4_grids_have_at_least_five_points_up_to_half_max(self) -> None:
        grids = [
            ab.GRID_1D_FERMION_N1024,
            ab.GRID_1D_RANDOM_N1024,
            ab.GRID_1D_QUENCH_EXCITED,
            ab.GRID_2D_FERMI_SURFACE,
            ab.GRID_2D_BOX_16,
            ab.GRID_2D_BOX_24,
            ab.GRID_2D_NC_24,
            ab.GRID_2D_THERMAL_32,
            ab.GRID_3D_BOX_16,
            ab.GRID_MOTZKIN_2048,
        ]
        for g in grids:
            half_pts = [L for L in g if L <= g[-1] / 2.0 + 1e-12]
            self.assertGreaterEqual(len(half_pts), 5, msg=f"Grid {g} has fewer than 5 pts <= L_max/2")

    def test_motzkin_curve_exact_matches_frozen_instrument(self) -> None:
        sizes = [4, 8, 16, 32]
        for s_col in (1, 2, 3):
            rows = ab.motzkin_curve_exact(sizes, s=s_col)
            self.assertEqual(len(rows), len(sizes))
            for n, row in zip(sizes, rows):
                ref = r8.motzkin_half_chain_entropy(n, s=s_col)
                self.assertAlmostEqual(row["entropy"], ref["entropy"], places=13)
                self.assertAlmostEqual(row["asymptotic_leading"], ref["asymptotic_leading"], places=13)

    def test_validate_breakers_receipt_positive_and_fail_closed_negatives(self) -> None:
        good = _build_minimal_valid_receipt()
        ab.validate_breakers_receipt(good)

        # Historical pre-amendment receipt verdict string also validates cleanly
        legacy_nc = copy.deepcopy(good)
        legacy_nc["negative_controls"]["nc1_3d_massless_boson_cubes"]["a2_ln_L"]["verdict"] = (
            "no break seen up to size 16"
        )
        ab.validate_breakers_receipt(legacy_nc)

        # Live eval_a2 output from amended r8_area_instrument integrates cleanly
        sizes = [8, 12, 16, 24, 32, 48, 64, 96, 128]
        live_nc = ab.eval_a2(sizes, [1.5 + 0.01 / L for L in sizes], dimension=1)
        self.assertFalse(live_nc["breaks_area_rule"])
        self.assertTrue(live_nc["verdict"].startswith("no growth above area seen up to size "))
        self.assertEqual(live_nc["empirical_label"], live_nc["verdict"])
        live_ok = copy.deepcopy(good)
        live_ok["negative_controls"]["nc3_1d_gapped_fermion_m0p5"]["a2_ln_L"] = live_nc
        ab.validate_breakers_receipt(live_ok)

        # Kernel authority != 0 must fail
        bad_ka = copy.deepcopy(good)
        bad_ka["kernel_authority"] = 1
        with self.assertRaises(ValueError):
            ab.validate_breakers_receipt(bad_ka)

        # Epistemic label != computed_not_proved must fail
        bad_ep = copy.deepcopy(good)
        bad_ep["epistemic_label"] = "proved"
        with self.assertRaises(ValueError):
            ab.validate_breakers_receipt(bad_ep)

        # Wrong plan commit must fail
        bad_pc = copy.deepcopy(good)
        bad_pc["plan_commit"] = "0000000"
        with self.assertRaises(ValueError):
            ab.validate_breakers_receipt(bad_pc)

        # Missing field_glossary explaining breaks_area_rule must fail
        bad_gl = copy.deepcopy(good)
        del bad_gl["field_glossary"]
        with self.assertRaises(ValueError):
            ab.validate_breakers_receipt(bad_gl)

        # Negative control false-positive break MUST fail closed (both legacy and amended wording)
        bad_nc = copy.deepcopy(good)
        bad_nc["negative_controls"]["nc1_3d_massless_boson_cubes"]["a2_ln_L"] = {
            "breaks_area_rule": True,
            "verdict": "growth seen up to size 16",
        }
        with self.assertRaises(ValueError):
            ab.validate_breakers_receipt(bad_nc)
        bad_nc_verdict = copy.deepcopy(good)
        bad_nc_verdict["negative_controls"]["nc1_3d_massless_boson_cubes"]["a2_ln_L"] = {
            "breaks_area_rule": False,
            "verdict": "growth seen up to size 16",
            "empirical_label": "no growth above area seen up to size 16",
        }
        with self.assertRaises(ValueError):
            ab.validate_breakers_receipt(bad_nc_verdict)

        # Missing family must fail
        bad_fam = copy.deepcopy(good)
        del bad_fam["families"]["family_8_motzkin_fredkin"]
        with self.assertRaises(ValueError):
            ab.validate_breakers_receipt(bad_fam)

        # Zero-PII guard catches leaked home path
        bad_pii = copy.deepcopy(good)
        bad_pii["note"] = "/home/" + "alice/secret"
        with self.assertRaises(ValueError):
            ab.validate_breakers_receipt(bad_pii)

    def test_committed_raw_receipt_if_present_passes_all_invariants(self) -> None:
        if not os.path.exists(RAW_RECEIPT_PATH):
            self.skipTest("Raw receipt not yet generated on disk")
        with open(RAW_RECEIPT_PATH, "r", encoding="utf-8") as fh:
            receipt = json.load(fh)
        ab.validate_breakers_receipt(receipt)
        self.assertIn("breaks_area_rule", receipt["field_glossary"])
        self.assertIn("growth seen up to size L", receipt["field_glossary"]["breaks_area_rule"])
        self.assertEqual(receipt["mode"], "full_table4")
        self.assertLess(receipt["max_mpmath_rel_diff"], 1e-10)
        for key, fam in receipt["families"].items():
            pv = str(fam["primary_verdict"])
            self.assertTrue(
                pv == "breaks the area rule" or pv.startswith("growth seen up to size "),
                msg=f"Primary breaker family {key} did not clear A2 (primary_verdict={pv!r})!",
            )
            self.assertTrue(
                fam["primary_empirical_label"].startswith("growth seen up to size "),
                msg=f"Primary breaker family {key} missing honest empirical label!",
            )
        for nc_key in (
            "nc1_3d_massless_boson_cubes",
            "nc2_2d_gapped_boson_m1p0",
            "nc2b_2d_gapped_boson_m0p5",
            "nc2c_2d_massless_boson_m0p0",
            "nc3_1d_gapped_fermion_m0p5",
        ):
            nc_entry = receipt["negative_controls"][nc_key]
            self.assertFalse(nc_entry["a2_ln_L"]["breaks_area_rule"])
            self.assertFalse(nc_entry["a2_linear_L"]["breaks_area_rule"])
            self.assertTrue(nc_entry["a2_ln_L"]["empirical_label"].startswith("no growth above area seen up to size "))
            self.assertTrue(nc_entry["a2_linear_L"]["empirical_label"].startswith("no growth above area seen up to size "))


@unittest.skipUnless(HAS_NUMPY, "NumPy not installed")
class TestR8AreaBreakersNumerical(unittest.TestCase):
    """Numerical exact-agreement checks (run under venv-gpu8 / numpy)."""

    def test_rainbow_Hplus_matches_full_hamiltonian_eigh(self) -> None:
        import numpy as np

        L, h = 12, 0.7
        N = 2 * L
        H = np.zeros((N, N), dtype=np.float64)
        for j in range(N - 1):
            tv = -(h ** abs(j - (L - 1)))
            H[j, j + 1] = tv
            H[j + 1, j] = tv
        C_ref = r8.fermion_quadratic_hamiltonian_correlator(H, mu=0.0)
        s_ref, _ = r8.fermion_entropy_from_corr(C_ref[:L, :L], fail_closed=True)
        res = ab.rainbow_1d_half_chain_entropy(L, h)
        self.assertAlmostEqual(res["entropy"], s_ref, places=12)

    def test_bipartite_polar_svd_matches_full_corr_matrix(self) -> None:
        import numpy as np

        N, L = 64, 16
        rng = np.random.default_rng(20270201)
        t_bond = rng.random(N) ** 2
        M = N // 2
        B = np.zeros((M, M), dtype=np.float64)
        a = np.arange(M)
        B[a, a] = -t_bond[2 * a]
        B[a, (a - 1) % M] = -t_bond[(2 * a - 1) % N]
        U, _, Vt = np.linalg.svd(B)
        W = U @ Vt
        idx = (5 + np.arange(L // 2)) % M
        W_s = W[np.ix_(idx, idx)]
        sv = np.linalg.svd(W_s, compute_uv=False)
        lam = 0.5 * (1.0 - np.clip(sv, 0.0, 1.0))
        pos = lam > 0.0
        s_svd = 2.0 * float(np.sum(-lam[pos] * np.log(lam[pos]) - (1.0 - lam[pos]) * np.log1p(-lam[pos])))

        C_sub = np.zeros((L, L), dtype=np.float64)
        np.fill_diagonal(C_sub, 0.5)
        C_sub[: L // 2, L // 2 :] = -0.5 * W_s
        C_sub[L // 2 :, : L // 2] = -0.5 * W_s.T
        s_full, _ = r8.fermion_entropy_from_corr(C_sub, fail_closed=True)
        self.assertAlmostEqual(s_svd, s_full, places=13)

    def test_fermion_staggered_quench_bloch_matches_real_space(self) -> None:
        import numpy as np

        # 1D check (N=16, L=8)
        N1, L1 = 16, 8
        d0, d1, t_q = 4.0, 0.2, 1.35
        H0 = np.zeros((N1, N1), dtype=np.float64)
        H1 = np.zeros((N1, N1), dtype=np.float64)
        for j in range(N1):
            jn = (j + 1) % N1
            H0[j, jn] = H0[jn, j] = -1.0
            H1[j, jn] = H1[jn, j] = -1.0
            sgn = 1.0 if (j % 2 == 0) else -1.0
            H0[j, j] = d0 * sgn
            H1[j, j] = d1 * sgn
        C_ref1 = r8.fermion_quadratic_hamiltonian_correlator(H0, mu=0.0, quench_h_final=H1, quench_time=t_q)[:L1, :L1]
        C_fast1 = ab.fermion_staggered_quench_submatrix((N1,), (L1,), d0, d1, t_q)
        self.assertLess(float(np.max(np.abs(C_ref1 - C_fast1))), 1e-13)

        # 2D check (N=6x6, L=3x3)
        N2, L2 = 6, 3
        sites_all = r8.box_sites((N2, N2))
        s2i = {pt: i for i, pt in enumerate(sites_all)}
        H0_2 = np.zeros((N2 * N2, N2 * N2), dtype=np.float64)
        H1_2 = np.zeros((N2 * N2, N2 * N2), dtype=np.float64)
        for x, y in sites_all:
            i = s2i[(x, y)]
            sgn = 1.0 if ((x + y) % 2 == 0) else -1.0
            H0_2[i, i] = d0 * sgn
            H1_2[i, i] = d1 * sgn
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = s2i[((x + dx) % N2, (y + dy) % N2)]
                H0_2[i, j] = -1.0
                H1_2[i, j] = -1.0
        C_full2 = r8.fermion_quadratic_hamiltonian_correlator(H0_2, mu=0.0, quench_h_final=H1_2, quench_time=t_q)
        sub_idx = [s2i[pt] for pt in r8.box_sites((L2, L2))]
        C_ref2 = C_full2[np.ix_(sub_idx, sub_idx)]
        C_fast2 = ab.fermion_staggered_quench_submatrix((N2, N2), (L2, L2), d0, d1, t_q)
        self.assertLess(float(np.max(np.abs(C_ref2 - C_fast2))), 1e-13)

    def test_boson_quench_parity_matches_full_general_cov(self) -> None:
        import numpy as np

        for lat_shape, box_shape in (((32,), (8,)), ((16, 16), (4, 4))):
            cor = r8.boson_finite_periodic_correlators(lat_shape, mass=0.5, quench={"mass_0": 4.0, "time": 2.5})
            s_par, _ = ab._boson_quench_box_entropy(cor, box_shape, fail_closed=True)
            sites = r8.box_sites(box_shape)
            sl = tuple(slice(0, L) for L in box_shape)
            xa = r8.assemble_full_matrix_from_kernel(cor["X"][sl], sites)
            pa = r8.assemble_full_matrix_from_kernel(cor["P"][sl], sites)
            ra = r8.assemble_full_matrix_from_kernel(cor["R"][sl], sites)
            s_full, _ = r8.boson_entropy_from_general_cov(np.block([[xa, ra], [ra, pa]]), fail_closed=True)
            self.assertAlmostEqual(s_par, s_full, places=12)

    def test_3d_fermion_correlator_cubic_symmetry_and_half_filling(self) -> None:
        import numpy as np

        C3, sym_err = ab.fermion_3d_tight_binding_correlator(5, mu=0.0, n_quad=32)
        self.assertAlmostEqual(float(C3[0, 0, 0]), 0.5, places=12)
        self.assertLess(sym_err, 1e-10)
        # Particle-hole symmetry: C(dx, dy, dz) == 0 for non-zero even dx+dy+dz at mu=0
        for dx in range(6):
            for dy in range(6):
                for dz in range(6):
                    if (dx + dy + dz) > 0 and ((dx + dy + dz) % 2 == 0):
                        self.assertLess(abs(float(C3[dx, dy, dz])), 1e-12)

    def test_1d_gapped_staggered_fermion_matches_periodic_ring(self) -> None:
        import numpy as np

        N = 128
        delta = 0.5
        H = np.zeros((N, N), dtype=np.float64)
        for j in range(N):
            jn = (j + 1) % N
            H[j, jn] = H[jn, j] = -1.0
            H[j, j] = delta if (j % 2 == 0) else -delta
        C_ring = r8.fermion_quadratic_hamiltonian_correlator(H, mu=0.0)[:16, :16]
        C_inf = ab.fermion_1d_gapped_staggered_corr(16, delta=delta, n_quad=256)
        self.assertLess(float(np.max(np.abs(C_ring - C_inf))), 1e-12)

    @unittest.skipUnless(HAS_SCIPY, "SciPy not installed")
    def test_3d_massless_thermal_boson_convergence(self) -> None:
        import numpy as np

        x28, p28, s28 = ab.boson_3d_massless_thermal_correlators(4, temperature=1.0, n_quad=28)
        x36, p36, s36 = ab.boson_3d_massless_thermal_correlators(4, temperature=1.0, n_quad=36)
        self.assertLess(float(np.max(np.abs(x28 - x36))), 2e-6)
        self.assertLess(float(np.max(np.abs(p28 - p36))), 1e-12)
        self.assertLess(abs(s28 - s36), 1e-11)
        self.assertGreater(s36, 0.2)

    @unittest.skipUnless(HAS_MPMATH, "mpmath not installed")
    def test_mpmath_verifiers_agree_with_fp64(self) -> None:
        import numpy as np

        # Complex Hermitian fermion C
        rng = np.random.default_rng(12345)
        occ = np.zeros(64, dtype=np.float64)
        occ[rng.choice(64, size=32, replace=False)] = 1.0
        c_r = np.fft.ifft(occ)
        C_sub = r8.assemble_full_matrix_from_signed_kernel(c_r, r8.box_sites((10,)), periodic_shape=(64,))
        sf, _ = r8.fermion_entropy_from_corr(C_sub, fail_closed=True)
        sm = ab.fermion_hermitian_entropy_mpmath(C_sub, dps=50)
        self.assertLess(abs(sf - sm) / max(abs(sm), 1e-300), 1e-12)

        # General 2n x 2n bosonic covariance
        cor = r8.boson_finite_periodic_correlators((32,), mass=0.5, quench={"mass_0": 4.0, "time": 1.8})
        xb = r8.assemble_box_parity_block(cor["X"][:8], (8,), (1,))
        pb = r8.assemble_box_parity_block(cor["P"][:8], (8,), (1,))
        rb = r8.assemble_box_parity_block(cor["R"][:8], (8,), (1,))
        gam = np.block([[xb, rb], [rb, pb]])
        sf_b, _ = r8.boson_entropy_from_general_cov(gam, fail_closed=True)
        sm_b = ab.boson_general_cov_entropy_mpmath(gam, dps=50)
        self.assertLess(abs(sf_b - sm_b) / max(abs(sm_b), 1e-300), 1e-12)

        # Rainbow mpmath QL vs FP64 H+ at L=16, h=0.5
        r_fp = ab.rainbow_1d_half_chain_entropy(16, 0.5, force_mpmath_dps=None)
        r_mp = ab.rainbow_1d_half_chain_entropy(16, 0.5, force_mpmath_dps=65)
        self.assertLess(abs(r_fp["entropy"] - r_mp["entropy"]) / r_mp["entropy"], 1e-12)


if __name__ == "__main__":
    unittest.main()
