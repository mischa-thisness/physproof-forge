"""Unit tests for guards.qca_liv_calibration (CNL-20261227-2F80, 0.00 CU stdlib)."""
from __future__ import annotations

import copy
import unittest

from guards import qca_liv_calibration as qca


class TestQcaLivCalibration(unittest.TestCase):
    def test_valid_lhaaso_2024_and_bcc_grid_convergence(self) -> None:
        ratio = qca.planck_to_eqg2_ratio(qca.LHAASO_EQG2_SUBLUMINAL_GEV)
        self.assertGreater(ratio, 1.76e7)
        self.assertLess(ratio, 1.78e7)

        receipt = qca.build_qca_liv_calibration_receipt()
        self.assertEqual(receipt["colab_cu_burned"], 0.0)
        self.assertEqual(receipt["scope"], qca.ALLOWED_BCC_ANISOTROPY_SCOPE)
        self.assertFalse(receipt["claims_universal_gap_g2_falsification"])

        by_n = {row["n_grid"]: row for row in receipt["grids"]}
        self.assertEqual(sorted(by_n.keys()), [16, 24, 32])
        for n, row in by_n.items():
            self.assertLess(abs(row["I_offdiag_xy"]), 1e-14, msg=f"off-diagonal anisotropy broken at N={n}")
        self.assertGreater(by_n[16]["relative_mismatch"], 0.07)
        self.assertGreater(by_n[24]["relative_mismatch"], 0.11)
        self.assertLess(by_n[24]["relative_mismatch"], 0.12)
        self.assertGreater(by_n[32]["relative_mismatch"], 0.11)
        self.assertLess(by_n[32]["relative_mismatch"], 0.12)

        delta_16_24 = abs(by_n[24]["relative_mismatch"] - by_n[16]["relative_mismatch"])
        delta_24_32 = abs(by_n[32]["relative_mismatch"] - by_n[24]["relative_mismatch"])
        self.assertLess(delta_24_32, 5e-3)
        self.assertLess(delta_24_32, 0.25 * delta_16_24)

        self.assertEqual(qca.audit_qca_liv_calibration_receipt(receipt), [])

    def test_rejects_stale_fermi_quadratic_baseline_and_existential_overclaim(self) -> None:
        valid = qca.build_qca_liv_calibration_receipt()

        stale = copy.deepcopy(valid)
        stale["eqg2_gev"] = qca.STALE_FERMI_LAT_2009_EQG2_GEV  # 1.3e11 GeV
        stale_violations = qca.audit_qca_liv_calibration_receipt(stale)
        self.assertTrue(
            any("stale_or_underestimated_lhaaso_eqg2" in v for v in stale_violations),
            msg=f"expected stale E_QG,2 rejection, got {stale_violations}",
        )

        bad_scope = copy.deepcopy(valid)
        bad_scope["scope"] = "universal_gap_g2_falsification"
        scope_violations = qca.audit_qca_liv_calibration_receipt(bad_scope)
        self.assertTrue(
            any("invalid_scope" in v for v in scope_violations),
            msg=f"expected invalid_scope rejection, got {scope_violations}",
        )

        overclaim = copy.deepcopy(valid)
        overclaim["claims_universal_gap_g2_falsification"] = True
        overclaim_violations = qca.audit_qca_liv_calibration_receipt(overclaim)
        self.assertTrue(
            any("overclaimed_scope" in v for v in overclaim_violations),
            msg=f"expected overclaimed_scope rejection, got {overclaim_violations}",
        )

        missing_scope = copy.deepcopy(valid)
        del missing_scope["scope"]
        self.assertTrue(qca.audit_qca_liv_calibration_receipt(missing_scope))


if __name__ == "__main__":
    unittest.main()
