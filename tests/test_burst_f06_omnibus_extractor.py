"""The omnibus extractor publishes only what `Omnibus.lean` and its modules say."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from campaigns.omnibus_extractor import (
    classify_containment_and_padding,
    emit_three_lab_v2_shards,
    extract_omnibus_data,
)

SAMPLE = """\
def m_one : Measurement where
  experimentName := "One"
  year := 2003
  value := 1
  uncertainty := 5 / 1000

noncomputable instance : TestablePrediction DefaultTest where
  theoreticalBound := Set.Icc (99 / 100) (101 / 100)
  measurement := m_one

noncomputable instance : TestablePrediction AuditedTest where
  theoreticalBound := Set.Icc (99 / 100) (101 / 100)
  measurement := m_one

noncomputable instance : TestablePrediction DeclaredTest where
  theoreticalBound := Set.Icc (99 / 100) (101 / 100)
  measurement := m_one

instance : PriorRegimeOf DeclaredTest where
  priorRegime := .DirectPriorFree
  priorNote := "Declared by hand"
"""

BELL = """\
def prov : RawDatasetProvenance where
  datasetId := "d"
  trialCount := 245
  dataReleaseTimestampUtc := 1445385600
  zeroBundledRawData := true

def discharge : RawDataDischarge where
  provenance := prov
  causalStatus := CausalStatus.RetrospectiveCanonical
"""

OMNIBUS = """\
noncomputable def validationChunk0 : List ValidatedPrediction :=
  [
    { Experiment := DefaultTest, consistent := a },
    { Experiment := AuditedTest, consistent := b, priorRegime := .DirectPriorFree, priorRegimeAudit := .ExplicitlyAudited },
    { Experiment := DeclaredTest, consistent := c }
  ]

noncomputable def refutationRegistry : List RefutedBound :=
  [
    { datum := m_one, rivalBand := (Set.Icc (0 : ℝ) (1 / 2)), refuted := d }
  ]

noncomputable def bandRegistry : List BandClaim :=
  [
    { datum := m_one, band := (Set.Icc 0 2), holds := e },
    { datum := m_one, band := (Set.Icc 0 3), holds := f, priorRegime := .ConditionalBranch, priorRegimeAudit := .ExplicitlyAudited }
  ]

def rawValidationRegistry : List RawDataDischarge :=
  [discharge]

theorem validationRegistry_length : validationRegistry.length = 3 := by rfl
theorem refutationRegistry_length : refutationRegistry.length = 1 := by rfl
theorem bandRegistry_length : bandRegistry.length = 2 := by rfl
theorem rawValidationRegistry_length : rawValidationRegistry.length = 1 := rfl
"""


class TestOmnibusExtractorHonesty(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "PhysProof"
        self.val = self.repo / "PhysProof" / "Validation"
        self.val.mkdir(parents=True)
        self._write()

    def _write(self, *, sample: str = SAMPLE, bell: str = BELL, omnibus: str = OMNIBUS) -> None:
        (self.val / "Sample.lean").write_text(sample, encoding="utf-8")
        (self.val / "Bell.lean").write_text(bell, encoding="utf-8")
        (self.val / "Omnibus.lean").write_text(omnibus, encoding="utf-8")

    def _emit(self, **kwargs: object) -> Path:
        out = self.root / "out"
        emit_three_lab_v2_shards(physproof_repo=self.repo, out_dir=out, physproof_sha="a" * 40, **kwargs)
        return out

    def test_default_prior_regime_is_not_published_as_prior_free(self) -> None:
        rows = extract_omnibus_data(self.repo)["predictions"]
        self.assertEqual(
            [(r["id"], r["prior_regime"], r["prior_regime_audit"]) for r in rows],
            [
                ("DefaultTest", "UnauditedLegacy", "UnauditedLegacy"),
                ("AuditedTest", "DirectPriorFree", "ExplicitlyAudited"),
                ("DeclaredTest", "DirectPriorFree", "UnauditedLegacy"),
            ],
        )

    def test_bands_carry_their_prior_regime(self) -> None:
        rows = extract_omnibus_data(self.repo)["bands"]
        self.assertEqual([r["prior_regime"] for r in rows], ["UnauditedLegacy", "ConditionalBranch"])

    def test_unknown_prior_regime_is_an_error(self) -> None:
        self._write(omnibus=OMNIBUS.replace("priorRegime := .ConditionalBranch", "priorRegime := .NewRegime"))
        with self.assertRaisesRegex(ValueError, "NewRegime"):
            extract_omnibus_data(self.repo)
        self._write(sample=SAMPLE.replace("priorRegime := .DirectPriorFree", "priorRegime := .NewRegime"))
        with self.assertRaisesRegex(ValueError, "NewRegime"):
            extract_omnibus_data(self.repo)

    def test_renamed_or_unreadable_registry_is_an_error(self) -> None:
        for old, new, registry in (
            ("def validationChunk0", "def validationPart0", "validationRegistry"),
            ("def refutationRegistry :", "def refutationRegistry2 :", "refutationRegistry"),
            ("def bandRegistry :", "def bandRegistry2 :", "bandRegistry"),
            ("def rawValidationRegistry :", "def rawValidationRegistry2 :", "rawValidationRegistry"),
            ("bandRegistry.length = 2", "bandRegistry.length = 3", "bandRegistry"),
            ("theorem bandRegistry_length", "theorem band_count", "bandRegistry"),
        ):
            with self.subTest(new=new):
                self.assertIn(old, OMNIBUS)
                self._write(omnibus=OMNIBUS.replace(old, new))
                with self.assertRaisesRegex(ValueError, registry):
                    extract_omnibus_data(self.repo)

    def test_raw_entry_without_definition_or_provenance_is_an_error(self) -> None:
        self._write(omnibus=OMNIBUS.replace("[discharge]", "[missingDischarge]"))
        with self.assertRaisesRegex(ValueError, "missingDischarge"):
            extract_omnibus_data(self.repo)
        self._write(bell=BELL.replace("provenance := prov", "provenance := otherProv"))
        with self.assertRaisesRegex(ValueError, "provenance"):
            extract_omnibus_data(self.repo)

    def test_landed_bridge_needs_its_module_in_the_repository(self) -> None:
        for landed in ({"B1": ["No.Such.Module"]}, {"B9": ["No.Such.Module"]}):
            with self.subTest(landed=landed), self.assertRaisesRegex(ValueError, "No.Such.Module"):
                self._emit(landed_bridges=landed)

    def test_recorded_hash_and_size_match_the_written_files(self) -> None:
        out = self._emit()
        shards = json.loads((out / "lab-v2.json").read_text(encoding="utf-8"))["shards"]
        for key, name in (("lab_omnibus", "lab-omnibus.json"), ("lab_campaigns", "lab-campaigns.json")):
            data = (out / name).read_bytes()
            self.assertEqual(shards[key]["raw_bytes"], len(data))
            self.assertEqual(shards[key]["sha256"], hashlib.sha256(data).hexdigest())

    def test_measurement_outside_the_band_is_not_a_subset(self) -> None:
        def mode(lo: float | None, hi: float | None) -> str:
            bound = {"kind": "x", "lo": lo, "hi": hi, "complement": False}
            return classify_containment_and_padding(value=10.0, uncertainty=1.0, bound=bound)[0]

        self.assertEqual(mode(20.0, 21.0), "disjoint")
        self.assertEqual(mode(20.0, None), "disjoint")
        self.assertEqual(mode(None, 5.0), "disjoint")
        self.assertEqual(mode(10.0, None), "interval_overlap")
        self.assertEqual(mode(9.0, None), "strict_subset")
        self.assertEqual(mode(None, 11.0), "strict_subset")
        self.assertEqual(mode(9.0, 11.0), "strict_subset")


if __name__ == "__main__":
    unittest.main()
