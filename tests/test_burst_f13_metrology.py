"""Metrology adapters: larger asymmetric error, no invented source, relative rounding."""
from __future__ import annotations

import unittest
from fractions import Fraction

from forge.metrology_edag import (
    emit_metrology_edag_and_jl,
    parse_bipm_dsi_quantity,
    parse_hepdata_101_table,
    parse_pdg_2026_record,
)


def _bins(*pairs: tuple[str, str]) -> list:
    values = [{"value": v, "errors": [{"symerror": e}]} for v, e in pairs]
    return parse_hepdata_101_table({"doi": "10.0000/test", "dependent_variables": [{"values": values}]})


class TestMetrologyFixes(unittest.TestCase):
    def test_pdg_keeps_the_larger_asymmetric_error(self) -> None:
        for pos, neg, want in (("0.1", "0.5", "0.5"), ("0.1", "-0.5", "0.5"), ("0.5", "0.1", "0.5")):
            m = parse_pdg_2026_record({"pdgid": "X", "value": "1", "error_positive": pos, "error_negative": neg})
            self.assertEqual(m.uncertainty_fraction(), Fraction(want))
        with self.assertRaises(ValueError):
            parse_pdg_2026_record({"pdgid": "X", "value": "1", "error_positive": "-0.1", "error_negative": "0.5"})

    def test_missing_doi_stays_missing_and_is_class_c(self) -> None:
        pdg = {"pdgid": "X", "value": "1", "error": "0.1"}
        dsi = {"si:label": "Y", "si:value": "1", "si:unit": "\\one", "uncertainty": "0.1"}
        found = [parse_pdg_2026_record(pdg), parse_bipm_dsi_quantity(dsi)]
        cited = [parse_pdg_2026_record({**pdg, "doi": "10.0000/a"}), parse_bipm_dsi_quantity({**dsi, "doi": "10.0000/b"})]
        self.assertEqual([m.doi for m in found], ["", ""])
        claims = emit_metrology_edag_and_jl(found + cited)["justification_logic"]["claims"]
        self.assertEqual([c["epistemic_class"] for c in claims], ["CLASS_C", "CLASS_C", "CLASS_A", "CLASS_A"])

    def test_small_uncertainty_is_not_inflated(self) -> None:
        a, b = _bins(("1e-9", "1e-10"), ("5e-9", "1e-10"))
        defeater = emit_metrology_edag_and_jl([a, b], branched_pairs=[(a, b, "small")])["justification_logic"]["defeaters"][0]
        self.assertTrue(defeater["isCounter"])
        self.assertAlmostEqual(defeater["tension_sigma"], 28.2843, places=3)

    def test_rounding_is_outward_and_at_most_one_part_in_a_million(self) -> None:
        for err in ("3.3333333333e-200", "7.77e-7", "0.9999999", "1", "12345.678901234"):
            true = Fraction(err)
            got = _bins(("1", err))[0].uncertainty_fraction()
            self.assertGreaterEqual(got, true)
            self.assertLessEqual(got, true * Fraction(1_000_001, 1_000_000))


if __name__ == "__main__":
    unittest.main()
