#!/usr/bin/env python3
"""Unit tests for campaigns/r8_area_decay.py (Round 8 AREA-4).

Pure-stdlib tests run under bare Python >= 3.10 (zero third-party packages);
numerical equivalence, signed-kernel Dirac reduction, 50-digit mpmath parity,
anisotropy guard, and Fermi-surface non-saturation tests run whenever
`numpy`/`scipy`/`mpmath` are available (all active in `venv-gpu8`).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import unittest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from campaigns import r8_area_decay as decay
from campaigns import r8_area_instrument as r8

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_MPMATH = importlib.util.find_spec("mpmath") is not None

RECEIPT_PATH = Path(__file__).resolve().parent.parent / "campaigns" / "receipts" / "r8_area_decay_raw.json"


def _make_mock_decay_receipt() -> dict:
    """Pure-stdlib synthetic valid receipt for testing fail-closed receipt validation."""
    ds = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
    ok_series = {
        f"a{i}": {
            "spacing": a,
            "distances": ds,
            "eta": [5.54e-3 / (d * d) for d in ds],
            "w_doubling_checks": [{"d_phys": 1.0, "eta_w": 5.5e-3, "eta_2w": 5.54e-3}],
        }
        for i, a in enumerate((1.0, 0.5, 1.0 / 3.0))
    }
    ok_a4 = r8.evaluate_a4_share_fades(ok_series, decay_law="power_law")
    bad_dirac_series = {
        f"a{i}": {
            "spacing": a,
            "distances": ds,
            "eta": [(5.54e-3 * (1.0 + 0.6 * a)) / (d * d) for d in ds],
            "w_doubling_checks": [{"d_phys": 1.0, "eta_w": 5.5e-3, "eta_2w": 5.54e-3}],
        }
        for i, a in enumerate((1.0, 0.5, 1.0 / 3.0))
    }
    bad_dirac_a4 = r8.evaluate_a4_share_fades(bad_dirac_series, decay_law="power_law")
    bad_fs_series = {
        f"a{i}": {
            "spacing": a,
            "distances": ds,
            "eta": [0.22 for _ in ds],
            "w_doubling_checks": [{"d_phys": 1.0, "eta_w": 0.22, "eta_2w": 0.34}],
        }
        for i, a in enumerate((1.0, 0.5, 1.0 / 3.0))
    }
    bad_fs_a4 = r8.evaluate_a4_share_fades(bad_fs_series, decay_law="power_law")
    bell_series = decay.build_bell_sheet_floor_series(ok_series, floor_c0=5.0e-4)
    bell_a4 = r8.evaluate_a4_share_fades(bell_series, decay_law="power_law")
    dirac_mock = {
        "a4_evaluation": ok_a4,
        "run1_preregistered": {"a4_evaluation": bad_dirac_a4},
        "run2a_amended": {"a4_evaluation": bad_dirac_a4},
        "run2b_exploratory_posthoc": {
            "post_hoc_exploratory_not_preregistered": True,
            "a4_evaluation": ok_a4,
        },
    }
    return {
        "schema": decay.SCHEMA_VERSION,
        "kernel_authority": 0,
        "epistemic_label": "computed_not_proved",
        "plan_commit": decay.PLAN_COMMIT,
        "run1_vs_run2_comparison": {
            "refinement_date": decay.RUN2_REFINEMENT_DATE,
            "refinement_reason": decay.RUN2_REFINEMENT_REASON,
            "run1_spacings": [1.0, 0.5, 1.0 / 3.0],
            "run2a_amended_spacings": [0.5, 1.0 / 3.0, 0.25],
            "tier1_preregistered_run1": {"standard_fading_fields_passed": 0, "standard_fading_fields_total": 4},
            "tier2_amended_run2a": {"standard_fading_fields_passed": 2, "standard_fading_fields_total": 4},
            "tier3_posthoc_exploratory_run2b": {"post_hoc_exploratory_not_preregistered": True},
        },
        "massless_scalar_3d": {"a4_evaluation": ok_a4},
        "massive_scalar_3d": {"a4_evaluation": ok_a4},
        "massless_dirac_3d": json.loads(json.dumps(dirac_mock)),
        "massive_dirac_3d": json.loads(json.dumps(dirac_mock)),
        "lifshitz_anisotropic_3d": {"axis_x": {"a4_evaluation": ok_a4}, "axis_y": {"a4_evaluation": ok_a4}},
        "negative_control_fermi_surface_3d": {
            "mu_0": {
                "a4_evaluation": bad_fs_a4,
                "run1_preregistered": {"a4_evaluation": bad_fs_a4},
                "run2_refined": {"a4_evaluation": bad_fs_a4},
            },
            "mu_neg1": {
                "a4_evaluation": bad_fs_a4,
                "run1_preregistered": {"a4_evaluation": bad_fs_a4},
                "run2_refined": {"a4_evaluation": bad_fs_a4},
            },
        },
        "adversarial_controls": {
            "bell_sheet_floor": {"a4_evaluation": bell_a4},
        },
    }


class TestR8AreaDecayStdlib(unittest.TestCase):
    """Pure-stdlib unit tests (zero numpy/scipy/mpmath required)."""

    def test_constants_and_casini_huerta_nf4_convention(self) -> None:
        self.assertEqual(decay.KERNEL_AUTHORITY, 0)
        self.assertEqual(decay.EPISTEMIC_LABEL, "computed_not_proved")
        self.assertEqual(decay.PLAN_COMMIT, "2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11")
        self.assertEqual(decay.DIRAC_3D_REAL_DOF, 4)
        self.assertAlmostEqual(decay.CASINI_HUERTA_KAPPA_B_D3, 5.54e-3, places=12)
        self.assertAlmostEqual(decay.CASINI_HUERTA_KAPPA_F_D3_PER_REAL_DOF, 5.38e-3, places=12)
        self.assertAlmostEqual(decay.CASINI_HUERTA_KAPPA_DIRAC_D3, 2.152e-2, places=12)

    def test_thick_slab_width_enforces_half_space_floor(self) -> None:
        self.assertEqual(decay.thick_slab_width_phys(0.5), 4.0)
        self.assertEqual(decay.thick_slab_width_phys(1.0), 4.0)
        self.assertEqual(decay.thick_slab_width_phys(6.0), 24.0)
        self.assertEqual(decay.thick_slab_width_phys(4.0, min_w=8.0, factor=8.0), 32.0)
        with self.assertRaises(ValueError):
            decay.thick_slab_width_phys(2.0, factor=2.0)
        with self.assertRaises(ValueError):
            decay.thick_slab_width_phys(0.0)

    def test_wilson_and_scalar_pole_mass_inverses(self) -> None:
        for m_phys in (0.25, 0.5, 1.0):
            for a in (0.5, 1.0 / 3.0, 0.25):
                m_bare = decay.wilson_bare_mass_for_pole_mass(m_phys, a, r_w=1.0)
                self.assertAlmostEqual(m_bare, math.expm1(m_phys * a), places=14)
                m_back = decay.wilson_pole_mass_from_bare(m_bare, a, r_w=1.0)
                self.assertAlmostEqual(m_back, m_phys, places=12)
                # General r_w = 0.5 round-trip
                m_bare_half = decay.wilson_bare_mass_for_pole_mass(m_phys, a, r_w=0.5)
                m_back_half = decay.wilson_pole_mass_from_bare(m_bare_half, a, r_w=0.5)
                self.assertAlmostEqual(m_back_half, m_phys, places=10)
        # Unrenormalized m*a = 0.25 at a=0.5 gives pole mass 2*ln(1.25) = 0.446287...
        self.assertAlmostEqual(decay.wilson_pole_mass_from_bare(0.25, 0.5), 2.0 * math.log(1.25), places=12)
        self.assertAlmostEqual(decay.scalar_pole_mass_from_bare(0.5, 1.0), 2.0 * math.asinh(0.25), places=12)

    def test_power_law_and_yukawa_fit_exact_recovery(self) -> None:
        ds = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
        pl_etas = [5.54e-3 * (d ** -2.0) for d in ds]
        pl = decay.fit_power_law_series(ds, pl_etas)
        self.assertAlmostEqual(pl["prefactor_C"], 5.54e-3, places=12)
        self.assertAlmostEqual(pl["exponent_alpha"], 2.0, places=12)
        self.assertAlmostEqual(pl["r2"], 1.0, places=12)

        yuk_etas = [0.012 * (d ** -1.5) * math.exp(-1.0 * d) for d in ds]
        yf = decay.fit_exponential_and_yukawa(ds, yuk_etas)
        yk = yf["yukawa_power_prefactor"]
        self.assertAlmostEqual(yk["prefactor_A"], 0.012, places=11)
        self.assertAlmostEqual(yk["power_p"], 1.5, places=11)
        self.assertAlmostEqual(yk["decay_rate_gamma"], 1.0, places=11)
        self.assertAlmostEqual(yk["r2"], 1.0, places=12)

    def test_bell_sheet_floor_rejected_by_a4(self) -> None:
        ds = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
        base = {
            f"a{i}": {
                "spacing": a,
                "distances": ds,
                "eta": [5.54e-3 / (d * d) for d in ds],
                "w_doubling_checks": [{"d_phys": 2.0, "eta_w": 5.4e-3 / 4, "eta_2w": 5.5e-3 / 4}],
            }
            for i, a in enumerate((1.0, 0.5, 1.0 / 3.0))
        }
        self.assertEqual(r8.evaluate_a4_share_fades(base, decay_law="power_law")["verdict"], "fades")
        floored = decay.build_bell_sheet_floor_series(base, floor_c0=5.0e-4)
        res = r8.evaluate_a4_share_fades(floored, decay_law="power_law")
        self.assertEqual(res["verdict"], "not_confirmed_fading")
        self.assertFalse(res["fades"])
        self.assertTrue(any("nonzero_floor_detected" in r for r in res["failure_reasons"]))

    def test_validate_area_decay_receipt_positive_and_fail_closed(self) -> None:
        valid = _make_mock_decay_receipt()
        decay.validate_area_decay_receipt(valid)

        # Bad epistemic label fails closed
        bad_ep = dict(valid, epistemic_label="proved")
        with self.assertRaises(ValueError):
            decay.validate_area_decay_receipt(bad_ep)

        # Bad kernel authority fails closed
        bad_ka = dict(valid, kernel_authority=1)
        with self.assertRaises(ValueError):
            decay.validate_area_decay_receipt(bad_ka)

        # Negative control falsely passing A4 fails closed
        bad_fs = json.loads(json.dumps(valid))
        bad_fs["negative_control_fermi_surface_3d"]["mu_0"]["a4_evaluation"]["verdict"] = "fades"
        bad_fs["negative_control_fermi_surface_3d"]["mu_0"]["a4_evaluation"]["fades"] = True
        with self.assertRaises(ValueError):
            decay.validate_area_decay_receipt(bad_fs)

        # Missing post_hoc_exploratory_not_preregistered flag on Run 2b fails closed
        bad_ph = json.loads(json.dumps(valid))
        bad_ph["massless_dirac_3d"]["run2b_exploratory_posthoc"]["post_hoc_exploratory_not_preregistered"] = False
        with self.assertRaises(ValueError):
            decay.validate_area_decay_receipt(bad_ph)

        # Missing three-tier summary fails closed
        bad_tier = json.loads(json.dumps(valid))
        del bad_tier["run1_vs_run2_comparison"]["tier2_amended_run2a"]
        with self.assertRaises(ValueError):
            decay.validate_area_decay_receipt(bad_tier)

        # Local path / PII fails closed (built dynamically so the test file itself stays zero-PII)
        bad_pii = dict(valid, note="/" + "home" + "/example_user/private")
        with self.assertRaises(ValueError):
            decay.validate_area_decay_receipt(bad_pii)

    def test_committed_raw_receipt_if_present(self) -> None:
        if not RECEIPT_PATH.exists():
            self.skipTest("Raw receipt not yet generated")
        data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
        decay.validate_area_decay_receipt(data)
        cmp_b = data["run1_vs_run2_comparison"]

        # Tier 1 (Pre-registered Run 1: a = 1, 1/2, 1/3 at d in [1, 12]): 0/4 standard fading fields pass
        self.assertEqual(cmp_b["tier1_preregistered_run1"]["standard_fading_fields_passed"], 0)
        self.assertEqual(cmp_b["tier1_preregistered_run1"]["standard_fading_fields_total"], 4)
        for sec in ("massless_scalar_3d", "massive_scalar_3d", "massless_dirac_3d", "massive_dirac_3d"):
            self.assertEqual(data[sec]["run1_preregistered"]["a4_evaluation"]["verdict"], "not_confirmed_fading")
        self.assertEqual(
            data["massive_dirac_3d"]["run1_preregistered_unrenormalized"]["a4_evaluation"]["verdict"],
            "not_confirmed_fading",
        )

        # Tier 2 (Amended Run 2a: a = 1/2, 1/3, 1/4 at d in [1, 12]): ONLY the two free scalars pass (2/4)!
        self.assertEqual(cmp_b["tier2_amended_run2a"]["standard_fading_fields_passed"], 2)
        self.assertEqual(cmp_b["tier2_amended_run2a"]["standard_fading_fields_total"], 4)
        self.assertEqual(data["massless_scalar_3d"]["run2_refined"]["a4_evaluation"]["verdict"], "fades")
        self.assertEqual(data["massive_scalar_3d"]["run2_refined"]["a4_evaluation"]["verdict"], "fades")
        self.assertEqual(data["massless_dirac_3d"]["run2a_amended"]["a4_evaluation"]["verdict"], "not_confirmed_fading")
        self.assertEqual(data["massive_dirac_3d"]["run2a_amended"]["a4_evaluation"]["verdict"], "not_confirmed_fading")
        self.assertEqual(
            data["massive_dirac_3d"]["run2a_amended_unrenormalized"]["a4_evaluation"]["verdict"],
            "not_confirmed_fading",
        )

        # Tier 3 (Post-hoc exploratory Run 2b, NOT pre-registered): Wilson-Dirac at 1/3, 1/4, 1/5 & shifted Lifshitz
        self.assertTrue(data["massless_dirac_3d"]["run2b_exploratory_posthoc"]["post_hoc_exploratory_not_preregistered"])
        self.assertTrue(data["massive_dirac_3d"]["run2b_exploratory_posthoc"]["post_hoc_exploratory_not_preregistered"])
        self.assertEqual(data["massless_dirac_3d"]["run2b_exploratory_posthoc"]["a4_evaluation"]["verdict"], "fades")
        self.assertEqual(data["massive_dirac_3d"]["run2b_exploratory_posthoc"]["a4_evaluation"]["verdict"], "fades")
        self.assertTrue(data["lifshitz_anisotropic_3d"]["post_hoc_exploratory_not_preregistered"])
        self.assertTrue(data["lifshitz_anisotropic_3d"]["window_shifted_from_preregistered_1_12"])
        self.assertEqual(data["lifshitz_anisotropic_3d"]["axis_x"]["a4_evaluation"]["verdict"], "fades")
        self.assertEqual(data["lifshitz_anisotropic_3d"]["axis_y"]["a4_evaluation"]["verdict"], "fades")
        self.assertTrue(
            data["lifshitz_anisotropic_3d"]["anisotropy_guard_verification"]["use_axis_degeneracy_true_rejected"]
        )

        # Fresh held-out odd-integer grid confirmation at a = 1/3, 1/4, 1/5
        ml_fresh = data["massless_dirac_3d"]["fresh_heldout_grid_confirmation"]["a4_evaluation"]
        ms_fresh = data["massive_dirac_3d"]["fresh_heldout_grid_confirmation"]["a4_evaluation"]
        self.assertEqual(ml_fresh["verdict"], "fades")
        self.assertLessEqual(ms_fresh["cross_spacing_pointwise_spread"], 0.15)
        self.assertEqual(ms_fresh["verdict"], "not_confirmed_fading")
        self.assertTrue(all("r2_below_limit" in r for r in ms_fresh["failure_reasons"]))

        # Fermi-surface negative control FAILS on BOTH Run 1 and Run 2a!
        for subk in ("mu_0", "mu_neg1"):
            for rk in ("run1_preregistered", "run2_refined"):
                self.assertEqual(
                    data["negative_control_fermi_surface_3d"][subk][rk]["a4_evaluation"]["verdict"],
                    "not_confirmed_fading",
                )


@unittest.skipUnless(HAS_NUMPY, "numpy required for numerical AREA-4 tests")
class TestR8AreaDecayNumerical(unittest.TestCase):
    """Numerical accuracy, symmetry, signed-kernel, and negative-control tests."""

    def test_boson_mi_1d_parity_matches_instrument_directly(self) -> None:
        w, g, m = 10, 3, 0.25
        ref = r8.boson_mutual_information_1d(w, g, w, m, gl_order=32, fail_closed=False)
        fast = decay.boson_mi_1d_parity(w, g, m, gl_order=32, fail_closed=False)
        self.assertAlmostEqual(fast["mutual_info_raw"], ref["mutual_info_raw"], delta=1e-12)
        self.assertTrue(fast["mi_diagnostic"]["safe"])

    def test_boson_correlators_resolved_aliasing_free_at_large_r(self) -> None:
        # Regression test: max_r=431 (w=192, g=48) must keep symplectic violation < 1e-11
        res = decay.boson_mi_1d_parity(192, 48, 0.02, gl_order=32, fail_closed=False)
        self.assertGreater(res["mutual_info_raw"], 0.0)
        self.assertFalse(
            any("symplectic_uncertainty_violated" in r for r in res["mi_diagnostic"]["reasons"])
        )

    def test_wilson_dirac_4x4_equals_2x_2x2_complex_and_real_signed_kernel(self) -> None:
        import numpy as np

        ky, kz, m_lat, r_w, w, g = 0.41, 0.73, 0.15, 1.0, 4, 2
        n_fft = 128
        kxs = 2.0 * math.pi * np.fft.fftfreq(n_fft)
        i2 = np.eye(2, dtype=np.complex128)
        z2 = np.zeros((2, 2), dtype=np.complex128)
        sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        beta4 = np.block([[i2, z2], [z2, -i2]])
        a1 = np.block([[z2, sx], [sx, z2]])
        a2 = np.block([[z2, sy], [sy, z2]])
        a3 = np.block([[z2, sz], [sz, z2]])

        p4_k = np.zeros((n_fft, 4, 4), dtype=np.complex128)
        p_perp = math.hypot(math.sin(ky), math.sin(kz))
        for idx_k, kx in enumerate(kxs):
            mw = m_lat + r_w * ((1.0 - math.cos(kx)) + (1.0 - math.cos(ky)) + (1.0 - math.cos(kz)))
            en = math.sqrt(math.sin(kx) ** 2 + p_perp ** 2 + mw ** 2)
            h4 = math.sin(kx) * a1 + math.sin(ky) * a2 + math.sin(kz) * a3 + mw * beta4
            p4_k[idx_k] = 0.5 * (np.eye(4) - h4 / en)
        c4_r = np.fft.ifft(p4_k, axis=0)

        sites_a = [(x,) for x in range(w)]
        sites_ab = [(x,) for x in range(w)] + [(x,) for x in range(w + g, 2 * w + g)]
        s4_a, _ = r8.fermion_entropy_from_corr(
            r8.assemble_full_matrix_from_signed_kernel(c4_r, sites_a, periodic_shape=(n_fft,)), fail_closed=False
        )
        s4_ab, _ = r8.fermion_entropy_from_corr(
            r8.assemble_full_matrix_from_signed_kernel(c4_r, sites_ab, periodic_shape=(n_fft,)), fail_closed=False
        )
        mi_4x4 = 2.0 * s4_a - s4_ab

        # Compare against both complex and real 2x2 signed-kernel builders
        m_perp = m_lat + r_w * ((1.0 - math.cos(ky)) + (1.0 - math.cos(kz)))
        for cplx in (True, False):
            tab, n_mod = decay.dirac_1d_signed_kernel_2x2(
                2 * w + g - 1, p_perp, m_perp, r_w=r_w, gl_order=32, complex_basis=cplx
            )
            sa, _ = r8.fermion_entropy_from_corr(
                r8.assemble_full_matrix_from_signed_kernel(tab, sites_a, periodic_shape=(n_mod,)), fail_closed=False
            )
            sab, _ = r8.fermion_entropy_from_corr(
                r8.assemble_full_matrix_from_signed_kernel(tab, sites_ab, periodic_shape=(n_mod,)), fail_closed=False
            )
            mi_2x2 = 2.0 * (2.0 * sa - sab)
            self.assertAlmostEqual(mi_2x2, mi_4x4, delta=1e-11)

        # Complex signed kernel MUST be rejected by real-even assemble_full_matrix_from_kernel
        tab_c, _ = decay.dirac_1d_signed_kernel_2x2(6, p_perp, m_perp, r_w=r_w, complex_basis=True)
        with self.assertRaises(ValueError):
            r8.assemble_full_matrix_from_kernel(tab_c[:, 0, 1], [(0,), (1,)])

    def test_fermi_surface_w_doubling_violates_saturation_threshold(self) -> None:
        r1 = decay.fermi_surface_mi_slabs_3d(8, 2, mu=0.0, n_quad=12)
        r2 = decay.fermi_surface_mi_slabs_3d(16, 2, mu=0.0, n_quad=12)
        rel_jump = (r2["mutual_info_raw"] - r1["mutual_info_raw"]) / r2["mutual_info_raw"]
        self.assertGreater(rel_jump, 0.25)  # Far above 5% A4 saturation threshold!

    def test_lifshitz_anisotropy_guard_fails_closed(self) -> None:
        lif_couplings = {
            (1, 0, 0): 1.0,
            (0, 1, 0): 8.0,
            (0, 2, 0): -1.0,
            (0, 0, 1): 8.0,
            (0, 0, 2): -1.0,
            (0, 1, 1): -2.0,
            (0, 1, -1): -2.0,
        }
        corr = r8.boson_finite_periodic_correlators((10, 10, 10), mass=0.3, couplings=lif_couplings)
        xs = corr["X"][:3, :3, :3]
        ps = corr["P"][:3, :3, :3]
        self.assertFalse(r8._check_axis_permutation_symmetry(xs))
        with self.assertRaises(ValueError):
            r8.boson_box_entropy(3, (3, 3, 3), use_symmetry=True, use_axis_degeneracy=True, correlator_tables=(xs, ps))
        res_ok = r8.boson_box_entropy(
            3, (3, 3, 3), use_symmetry=True, use_axis_degeneracy=False, correlator_tables=(xs, ps)
        )
        self.assertGreater(res_ok["entropy"], 0.0)

    @unittest.skipUnless(HAS_MPMATH, "mpmath required for 50-digit verification test")
    def test_mpmath_fast_correlator_and_1d_mi_match_reference(self) -> None:
        xr, pr = r8.boson_1d_infinite_correlators_mpmath(10, "0.5", dps=50)
        xf, pf = decay.boson_1d_correlators_mpmath_fast(10, "0.5", dps=50)
        for a, b in zip(xr, xf):
            self.assertLess(float(abs(a - b)), 1e-45)
        for a, b in zip(pr, pf):
            self.assertLess(float(abs(a - b)), 1e-45)

        mi_fp = decay.boson_mi_1d_parity(6, 3, 0.5, gl_order=32, fail_closed=False)["mutual_info_raw"]
        mi_mp = decay.boson_mi_1d_mpmath(6, 3, "0.5", dps=50)
        self.assertLess(abs(mi_fp - mi_mp) / mi_mp, 1e-10)

        # 50-digit Wilson-Dirac 1D check
        tab, n_mod = decay.dirac_1d_signed_kernel_2x2(13, 0.3, 0.2, r_w=1.0, gl_order=32)
        sa, _ = r8.fermion_entropy_from_corr(
            r8.assemble_full_matrix_from_signed_kernel(tab, [(x,) for x in range(5)], periodic_shape=(n_mod,)),
            fail_closed=False,
        )
        sab, _ = r8.fermion_entropy_from_corr(
            r8.assemble_full_matrix_from_signed_kernel(
                tab, [(x,) for x in range(5)] + [(x,) for x in range(8, 13)], periodic_shape=(n_mod,)
            ),
            fail_closed=False,
        )
        mi_d_fp = 2.0 * (2.0 * sa - sab)
        mi_d_mp = decay.dirac_1d_mi_mpmath(5, 3, 0.3, 0.2, r_w=1.0, dps=50)
        self.assertLess(abs(mi_d_fp - mi_d_mp) / mi_d_mp, 1e-10)


if __name__ == "__main__":
    unittest.main()
