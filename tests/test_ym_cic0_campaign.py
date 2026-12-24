"""Unit & negative-polarity mutant tests for Wave 2 Yang-Mills pure-CIC_0 dual-kernel certificates."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import tempfile
import unittest

from campaigns.ym_lattice_gribov_campaign import (
    YMCampaignGuardError,
    build_lab_ym_manifest,
    validate_cu_budget,
    validate_fp64_sku,
    validate_teardown_target,
)
from forge.nanoda_fastpath import (
    NanodaFastPathError,
    resolve_default_kernel_wasm,
    verify_cic0_closure_with_nanoda,
)
from forge.ym_cic0_cert import (
    AREA_LAW_DECL,
    GRIBOV_COPY_DECL,
    StereoQuatSpec,
    build_area_law_ndjson,
    build_from_wave2_results,
    build_gribov_copy_ndjson,
    resolve_default_noetheron_wasm,
    stereographic_project_exact,
    verify_bdag_with_noetheron,
)


class TestYMCic0AndCampaign(unittest.TestCase):
    def test_valid_guards_pass(self) -> None:
        self.assertEqual(validate_fp64_sku("a100"), "a100")
        self.assertEqual(validate_fp64_sku("h100"), "h100")
        self.assertEqual(validate_fp64_sku("cpu_highram"), "cpu_highram")
        self.assertEqual(validate_cu_budget(2.5)["max_cu"], 8.0)
        self.assertEqual(validate_teardown_target("physproof-ym"), "physproof-ym")

    def test_banned_fp64_sku_rejected(self) -> None:
        for banned in ("t4", "l4", "g4", "tpu-v6e"):
            with self.assertRaises(YMCampaignGuardError):
                validate_fp64_sku(banned)
        with self.assertRaises(YMCampaignGuardError):
            validate_fp64_sku("a100", jax_enable_x64=False)

    def test_cu_budget_cap_rejected(self) -> None:
        with self.assertRaises(YMCampaignGuardError):
            validate_cu_budget(8.5)
        with self.assertRaises(YMCampaignGuardError):
            validate_cu_budget(1.0, treasury_cu=3500.5)

    def test_sibling_teardown_rejected(self) -> None:
        for sibling in (
            "physproof-cpt",
            "physproof-linter",
            "physproof-alphaproof",
            "physproof-main",
            "physproof-metal",
        ):
            with self.assertRaises(YMCampaignGuardError):
                validate_teardown_target(sibling)

    def test_stereographic_projection_exact_pythagorean(self) -> None:
        spec = stereographic_project_exact([0.75, 0.35, -0.40, 0.39], m=4, ensure_pos_q0=True)
        a0, a1, a2, a3 = spec.numerators
        self.assertEqual(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3, spec.den * spec.den)
        self.assertGreater(a0, 0)

    def test_emitter_fails_closed_without_clamping(self) -> None:
        bad_results = {
            "su2_4d": {
                "beta_scan": [
                    {
                        "beta": 1.0,
                        "wilson_loops": {
                            "1x1": {"mean": 0.25},
                            "1x2": {"mean": 0.05},
                            "2x1": {"mean": 0.05},
                            "2x2": {"mean": 0.02},  # w11*w22 = 0.005 > w12*w21 = 0.0025 -> chi(2,2) < 0!
                            "3x3": {"mean": 0.001},
                        },
                    }
                ]
            }
        }
        with tempfile.TemporaryDirectory(prefix="ym-noclamp-") as td:
            with self.assertRaises(ValueError):
                build_from_wave2_results(bad_results, Path(td))

    def test_dual_kernel_closures_and_manifest_end_to_end(self) -> None:
        kernel_wasm = resolve_default_kernel_wasm()
        noeth_wasm = resolve_default_noetheron_wasm()
        if kernel_wasm is None or noeth_wasm is None:
            self.skipTest("Sibling physproof-live Wasm kernels not present")

        with tempfile.TemporaryDirectory(prefix="ym-cic0-test-") as td:
            out_dir = Path(td)
            receipt = build_from_wave2_results({}, out_dir)
            for key in ("ym_area_law_cic0", "ym_gribov_copy_cic0"):
                c = receipt["closures"][key]
                self.assertEqual(c["axioms"], [])
                self.assertEqual(c["tier"], "zero_axiom")
                self.assertLess(c["raw_bytes"], 1_048_576)
                self.assertLess(c["kernel_wasm_ms"], 500.0)
                self.assertEqual(c["noetheron_wasm_rc"], 0)
                self.assertFalse(c["bdag_uses_classical"])
                self.assertFalse(c["bdag_uses_quot"])
                self.assertGreater(c["mmb_bytes"], 100)
                self.assertTrue((out_dir / f"{key}.ndjson.gz").is_file())
                self.assertTrue((out_dir / f"{key}.bdag").is_file())
                self.assertTrue((out_dir / f"{key}.mm0").is_file())
                self.assertTrue((out_dir / f"{key}.mmb").is_file())

            manifest = build_lab_ym_manifest({"hardware": {"device_kind": "cpu_highram", "fp64_verified": True}}, receipt)
            self.assertEqual(manifest["schema"], "ppl-lab-ym-v1")
            self.assertEqual(manifest["wave1_axioms_retired"]["retired_count"], 4)
            raw_json = json.dumps(manifest)
            self.assertNotIn("/home/", raw_json)

    def test_negative_polarity_mutants_rejected_by_kernels(self) -> None:
        kernel_wasm = resolve_default_kernel_wasm()
        noeth_wasm = resolve_default_noetheron_wasm()
        if kernel_wasm is None or noeth_wasm is None:
            self.skipTest("Sibling physproof-live Wasm kernels not present")

        lA = StereoQuatSpec(1, 0, 0, m=2)
        lB = StereoQuatSpec(0, 1, 0, m=2)
        lC = StereoQuatSpec(0, 0, 1, m=2)
        lD = StereoQuatSpec(1, 1, 0, m=2)
        g0, g1, g2, g3 = (
            StereoQuatSpec(1, 0, 1, m=2),
            StereoQuatSpec(0, 1, 1, m=2),
            StereoQuatSpec(1, 1, 0, m=2),
            StereoQuatSpec(1, 0, -1, m=2),
        )

        with tempfile.TemporaryDirectory(prefix="ym-cic0-mut-") as td:
            td_p = Path(td)

            # Mutant 1: Break strong-coupling contraction (24 * 1 >= 20)
            bad_area_ndjson = build_area_law_ndjson(
                beta_num=1, beta_den=20,
                w11=250000, w12=62500, w21=62500, w22=14000, w33=500, w_den=1000000,
                link_a=lA, link_b=lB, link_c=lC, link_d=lD, g0=g0, g1=g1, g2=g2, g3=g3,
            )
            bad_area_gz = td_p / "bad_area.ndjson.gz"
            bad_area_gz.write_bytes(gzip.compress(bad_area_ndjson.encode("utf-8")))
            with self.assertRaises(NanodaFastPathError):
                verify_cic0_closure_with_nanoda(bad_area_gz, AREA_LAW_DECL)

            # Mutant 2: Break Creutz positivity (W(1,1)*W(2,2) >= W(1,2)*W(2,1))
            bad_creutz_ndjson = build_area_law_ndjson(
                beta_num=1, beta_den=30,
                w11=250000, w12=62500, w21=62500, w22=20000, w33=500, w_den=1000000,
                link_a=lA, link_b=lB, link_c=lC, link_d=lD, g0=g0, g1=g1, g2=g2, g3=g3,
            )
            bad_creutz_gz = td_p / "bad_creutz.ndjson.gz"
            bad_creutz_gz.write_bytes(gzip.compress(bad_creutz_ndjson.encode("utf-8")))
            with self.assertRaises(NanodaFastPathError):
                verify_cic0_closure_with_nanoda(bad_creutz_gz, AREA_LAW_DECL)

            # Mutant 3: Abelian U(1) subgroup links in Gribov witness rejected by non-Abelian commutator check!
            abelian_ndjson, _ = build_gribov_copy_ndjson(
                link_a=StereoQuatSpec(1, 0, 0, m=2),
                link_b=StereoQuatSpec(-1, 0, 0, m=2),  # commutes with link_a!
                link_c=StereoQuatSpec(1, 0, 0, m=2),
                link_d=StereoQuatSpec(-1, 0, 0, m=2),
                gauge_h=StereoQuatSpec(1, 1, 0, m=2),
            )
            abelian_gz = td_p / "bad_abelian.ndjson.gz"
            abelian_gz.write_bytes(gzip.compress(abelian_ndjson.encode("utf-8")))
            with self.assertRaises(NanodaFastPathError):
                verify_cic0_closure_with_nanoda(abelian_gz, GRIBOV_COPY_DECL)

            # Mutant 4: Non-zero-mean Gribov vector rejected
            non_zero_mean = [1, 0, 0] * 8
            bad_gribov_ndjson, _ = build_gribov_copy_ndjson(
                link_a=StereoQuatSpec(1, 0, 0, m=2),
                link_b=StereoQuatSpec(0, 1, 0, m=2),
                link_c=StereoQuatSpec(0, 0, 1, m=2),
                link_d=StereoQuatSpec(0, 0, -1, m=2),
                gauge_h=StereoQuatSpec(1, 1, 0, m=2),
                override_v_neg=non_zero_mean,
            )
            bad_gribov_gz = td_p / "bad_gribov.ndjson.gz"
            bad_gribov_gz.write_bytes(gzip.compress(bad_gribov_ndjson.encode("utf-8")))
            with self.assertRaises(NanodaFastPathError):
                verify_cic0_closure_with_nanoda(bad_gribov_gz, GRIBOV_COPY_DECL)

            # Mutant 5: Corrupted BDAG payload rejected by noetheron.wasm
            with self.assertRaises(NanodaFastPathError):
                verify_bdag_with_noetheron(b"BDAG\x00\xffcorrupted-payload")


if __name__ == "__main__":
    unittest.main()
