"""The CLF-CBF checker must reject a false eigenvalue bound and must not state an uncomputed margin."""
from __future__ import annotations

from dataclasses import replace
import unittest

from control.clf_cbf_crown_nd import (
    CLFCBF_SYSTEM_NAMES,
    Q_SCALE,
    build_smoke_clfcbf_system,
    check_clfcbf_leaf,
    check_clfcbf_spec_valid,
    merge_and_verify_bab_shards,
    verify_clfcbf_system_end_to_end,
)
from control import clf_cbf_crown_nd as clf


class TestBurstF12ClfCbf(unittest.TestCase):
    def test_false_eigenvalue_bound_is_rejected(self) -> None:
        for name in CLFCBF_SYSTEM_NAMES:
            spec, shards = build_smoke_clfcbf_system(name)
            self.assertEqual(check_clfcbf_spec_valid(spec), (True, []))
            for bad in (10**12, 2 * Q_SCALE):
                bad_spec = replace(spec, lam_min_pz_q20=bad)
                ok, errs = check_clfcbf_spec_valid(bad_spec)
                self.assertFalse(ok)
                self.assertTrue(any(e.startswith("lam_min_pz") for e in errs), errs)
                self.assertFalse(merge_and_verify_bab_shards(bad_spec, shards)["ok"])

    def test_quadrotor_bound_is_below_the_smallest_eigenvalue(self) -> None:
        spec, _ = build_smoke_clfcbf_system("quadrotor3d12d")
        # The 2x2 blocks [[2, 0.75], [0.75, 1]] have the smallest eigenvalue 0.599: 1.0 is too large.
        self.assertFalse(check_clfcbf_spec_valid(replace(spec, lam_min_pz_q20=Q_SCALE))[0])
        self.assertFalse(check_clfcbf_spec_valid(replace(spec, lam_min_pz_q20=6 * Q_SCALE // 10))[0])
        self.assertTrue(check_clfcbf_spec_valid(replace(spec, lam_min_pz_q20=59 * Q_SCALE // 100))[0])

    def test_no_unsafe_separation_claim_without_a_certified_leaf(self) -> None:
        spec, shards = build_smoke_clfcbf_system("quadrotor3d12d")
        relabelled = tuple(
            replace(
                sh,
                leaves=tuple(replace(lf, kind="out") if lf.kind == "unsafe_sep" else lf for lf in sh.leaves),
            )
            for sh in shards
        )
        self.assertTrue(all(check_clfcbf_leaf(spec, lf)[0] for sh in relabelled for lf in sh.leaves))
        for cert_shards, stated in ((shards, True), (relabelled, False)):
            merge = merge_and_verify_bab_shards(spec, cert_shards)
            self.assertTrue(merge["ok"], merge["errors"])
            self.assertEqual(merge["tightest_unsafe_h_q20"] is not None, stated)
            lean = clf.emit_lean4_clfcbf_cert(spec, merge, {"ok": True})
            self.assertEqual("theorem unsafe_barrier_separation_ok" in lean, stated)
            self.assertEqual("def tightestUnsafeHQ20" in lean, stated)
            coanchor = clf.emit_clfcbf_mm0_and_lpr_coanchor(spec, merge)
            self.assertEqual("_unsafe_sep" in coanchor["mm0_text"], stated)
            self.assertEqual(coanchor["claims_count"], 3 if stated else 2)
        self.assertTrue(verify_clfcbf_system_end_to_end(spec, relabelled)["ok"])


if __name__ == "__main__":
    unittest.main()
