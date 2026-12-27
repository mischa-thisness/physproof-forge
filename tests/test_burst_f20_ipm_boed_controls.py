"""The Landauer data, the synthetic null control and the convergence check of wave2/ipm_boed_fp64.py."""
from __future__ import annotations

import json
import unittest
from unittest import mock

from wave2 import ipm_boed_fp64 as ipm


class TestIpmBoedControls(unittest.TestCase):
    def test_landauer_bundle_holds_only_the_printed_value(self) -> None:
        self.assertEqual(
            [(t.w_mean_1e6, t.sigma_1e6, t.doi) for t in ipm.LANDAUER_PUBLISHED_TRAJECTORIES],
            [(710_000, 30_000, "10.1103/PhysRevLett.113.190601")],
        )
        text = json.dumps(ipm.build_landauer_e4_certificate_bundle())
        for withdrawn in ("Berut", "nTrajectories", "860000", "1050000", "combined_asymptotic"):
            self.assertNotIn(withdrawn, text)

    def test_null_control_finds_planted_signals(self) -> None:
        rep = ipm.run_autophysis_arbball_oed_suite()
        self.assertEqual(rep["synthetic_null_false_positives"], 0)
        self.assertEqual(rep["synthetic_planted_signals_found"], 100)

    def test_null_control_fails_for_a_bound_without_width(self) -> None:
        def mean_only(samples, **_kwargs):
            return ipm.ArbBallExact(mid=sum(samples) // len(samples), rad=0, exp=-20)

        with mock.patch.object(ipm, "empirical_bernstein_dyadic_lb", mean_only):
            rep = ipm.run_autophysis_arbball_oed_suite()
        self.assertGreater(rep["synthetic_null_false_positives"], 0)
        self.assertFalse(rep["g2_oed_gate_pass"])

    def test_non_finite_convergence_statistics_are_rejected(self) -> None:
        for key, error in (("max_split_rhat", "hmc_rhat_not_converged"), ("min_ess", "hmc_ess_too_low")):
            for value in (float("nan"), float("inf"), float("-inf")):
                payload = ipm.build_lane2_class_c_summary()
                payload["hmc_u1_lmu_ltau"] = {**payload["hmc_u1_lmu_ltau"], key: value}
                ok, errs = ipm.validate_lane2_class_c_payload(payload)
                self.assertFalse(ok)
                self.assertTrue(any(e.startswith(error) for e in errs), (key, value, errs))


if __name__ == "__main__":
    unittest.main()
