"""Frozen GWOSC 27-event rule table, query helper, exclusion classifier, and manifest verifier.

Reproduces the Round 9 RING selection rule against live GWOSC public catalogs as of 2027-01-01:
  - network matched-filter SNR >= 20.0
  - source-frame primary mass m1 >= 5.0 M_sun and secondary mass m2 >= 5.0 M_sun

Pure Python >= 3.10 standard library only. Zero raw strain data and zero published posterior
samples are stored in this repository.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence
import urllib.request

from guards.pple_receipt import find_pii_or_local_paths

RULE_AS_OF_DATE = "2027-01-01"
RULE_MIN_NETWORK_SNR = 20.0
RULE_MIN_COMPONENT_MASS_MSUN = 5.0
RULE_MAX_MASS_RATIO_NRSUR7DQ4 = 6.0

GWOSC_ALLEVENTS_URL = "https://gwosc.org/eventapi/json/allevents/"
GWOSC_DATA_LICENSE_SPDX = "CC-BY-4.0"

# Verbatim acknowledgment requested by https://gwosc.org/acknowledgement/
GWOSC_CREDIT_LINE = (
    "This research has made use of data or software obtained from the Gravitational Wave Open "
    "Science Center (gwosc.org), a service of the LIGO Scientific Collaboration, the Virgo "
    "Collaboration, and KAGRA. This material is based upon work supported by NSF's LIGO "
    "Laboratory which is a major facility fully funded by the National Science Foundation, as "
    "well as the Science and Technology Facilities Council (STFC) of the United Kingdom, the "
    "Max-Planck-Society (MPS), and the State of Niedersachsen/Germany for support of the "
    "construction of Advanced LIGO and construction and operation of the GEO600 detector. "
    "Additional support for Advanced LIGO was provided by the Australian Research Council. "
    "Virgo is funded, through the European Gravitational Observatory (EGO), by the French "
    "Centre National de Recherche Scientifique (CNRS), the Italian Istituto Nazionale di "
    "Fisica Nucleare (INFN) and the Dutch Nikhef, with contributions by institutions from "
    "Belgium, Germany, Greece, Hungary, Ireland, Japan, Monaco, Poland, Portugal, Spain. "
    "KAGRA is supported by Ministry of Education, Culture, Sports, Science and Technology "
    "(MEXT), Japan Society for the Promotion of Science (JSPS) in Japan; National Research "
    "Foundation (NRF) and Ministry of Science and ICT (MSIT) in Korea; Academia Sinica (AS) "
    "and National Science and Technology Council (NSTC) in Taiwan."
)

# Pre-opening exclusion reason codes (ONLY these three are allowed before opening a box)
EXCLUSION_NO_STRAIN_DATA = "NO_DETECTOR_STRAIN_DATA"
EXCLUSION_CATALOG_GLITCH = "CATALOG_GLITCH_IN_ANALYSIS_WINDOW"
EXCLUSION_MASS_RATIO_GT_6 = "MASS_RATIO_EXCEEDS_NRSUR7DQ4_LIMIT"

ALLOWED_EXCLUSION_REASONS: frozenset[str] = frozenset(
    {
        EXCLUSION_NO_STRAIN_DATA,
        EXCLUSION_CATALOG_GLITCH,
        EXCLUSION_MASS_RATIO_GT_6,
    }
)

# Trap and data-quality flags recorded before opening any closed box
TRAP4_H1_CALIBRATION_UNCERTAIN = "TRAP4_H1_CALIBRATION_UNCERTAIN"
TRAP4_H1_CALIBRATION_C01_VERIFIED = "TRAP4_H1_CALIBRATION_C01_VERIFIED"
TRAP7_SINGLE_DETECTOR = "TRAP7_SINGLE_DETECTOR"
TRAP8_HIGH_MASS_SPIN_MODEL_DISAGREEMENT = "TRAP8_HIGH_MASS_SPIN_MODEL_DISAGREEMENT"
NOTE_GWOSC_L1_CBC_CAT2_VETO = "NOTE_GWOSC_L1_CBC_CAT2_VETO"
NOTE_GWTC5_HIGH_FREQ_SPURIOUS = "NOTE_GWTC5_HIGH_FREQ_SPURIOUS"
NOTE_GWTC5_L1_LOW_FREQ_GLITCH_30HZ = "NOTE_GWTC5_L1_LOW_FREQ_GLITCH_30HZ"
NOTE_L1_GLITCH_POST_1P4S = "NOTE_L1_GLITCH_POST_1P4S"
NOTE_IAS_O3A_ALT_VERSION = "NOTE_IAS_O3A_ALT_VERSION"
NOTE_IAS_O3A_LATEST_VERSION = NOTE_IAS_O3A_ALT_VERSION

# Low-mass events requiring 16,384 Hz GWOSC strain so f_220(M_f, chi_f) <= 0.85 * f_Nyquist
LOW_MASS_16KHZ_EVENTS: frozenset[str] = frozenset(
    {
        "GW230627_015337",
        "GW240925_005809",
        "GW250830_102418",
        "GW241102_124058",
        "GW250328_054027",
        "GW250119_190238",
        "GW241011_233834",
        "GW251014_113323",
    }
)

# Pre-registered Trap 2 three loudest multi-detector events (GW230814 & GW250701 are single-det L1)
TRAP2_THREE_LOUDEST_MULTI_DETECTOR: tuple[str, ...] = (
    "GW250114_082203",
    "GW250207_115645",
    "GW240920_124024",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GWOSC_URL_RE = re.compile(r"^https://gwosc\.org/")


@dataclass(frozen=True)
class RingEventSpec:
    """Immutable metadata for one merger in the frozen 27-event RING rule catalog."""

    box_index: int
    short_name: str
    common_name: str
    gwosc_version_key: str
    catalog: str
    observing_run: str
    gps_merger_s: float
    network_snr: float
    mass_1_source_msun: float
    mass_2_source_msun: float
    chi_eff: float | None
    final_mass_source_msun: float | None
    redshift: float | None
    detectors: tuple[str, ...]
    strain_detectors_listed: tuple[str, ...]
    is_rehearsal: bool = False
    already_publicly_analyzed: bool = False
    has_strain_data: bool = True
    catalog_glitch_in_window: bool = False
    include_in_primary_sum_by_default: bool = True
    include_in_e4_primary: bool = True
    recommended_sample_rate_hz: int = 4096
    strain_urls_16k_4096: tuple[tuple[str, int, str], ...] = ()
    adjacent_noise_urls_4k_4096: tuple[tuple[str, int, str], ...] = ()
    trap_flags: tuple[str, ...] = ()
    doi: str = ""
    notes: str = ""

    @property
    def mass_ratio_q(self) -> float:
        if self.mass_2_source_msun <= 0.0:
            raise ValueError(f"invalid mass_2_source_msun={self.mass_2_source_msun} for {self.common_name}")
        return self.mass_1_source_msun / self.mass_2_source_msun


# Frozen 27-event rule table ordered quietest-first (box_index 1..27), verified against
# https://gwosc.org/eventapi/json/allevents/ and GWOSC v2 event-versions on 2027-01-02.
FROZEN_CATALOG_27: tuple[RingEventSpec, ...] = (
    RingEventSpec(
        box_index=1,
        short_name="GW200224",
        common_name="GW200224_222234",
        gwosc_version_key="GW200224_222234-v1",
        catalog="GWTC-3-confident",
        observing_run="O3b",
        gps_merger_s=1266618172.4,
        network_snr=20.0,
        mass_1_source_msun=40.0,
        mass_2_source_msun=32.7,
        chi_eff=0.10,
        final_mass_source_msun=68.7,
        redshift=0.32,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        doi="https://doi.org/10.7935/b024-1886",
        notes="CBC_CAT1/2/3 continuous across merger in H1, L1, V1.",
    ),
    RingEventSpec(
        box_index=2,
        short_name="GW250830",
        common_name="GW250830_102418",
        gwosc_version_key="GW250830_102418-v1",
        catalog="GWTC-6.0",
        observing_run="O4c",
        gps_merger_s=1440584676.8,
        network_snr=20.2,
        mass_1_source_msun=10.3,
        mass_2_source_msun=8.26,
        chi_eff=-0.02,
        final_mass_source_msun=17.73,
        redshift=0.10,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        recommended_sample_rate_hz=16384,
        strain_urls_16k_4096=(
            ("H1", 1440583680, "https://gwosc.org/archive/data/O4c_16KHZ_R1/1439694848/H-H1_GWOSC_O4c_16KHZ_R1-1440583680-4096.hdf5"),
            ("L1", 1440583680, "https://gwosc.org/archive/data/O4c_16KHZ_R1/1439694848/L-L1_GWOSC_O4c_16KHZ_R1-1440583680-4096.hdf5"),
            ("V1", 1440583680, "https://gwosc.org/archive/data/O4c_16KHZ_R1/1439694848/V-V1_GWOSC_O4c_16KHZ_R1-1440583680-4096.hdf5"),
        ),
        doi="https://doi.org/10.7935/mfe7-gm11",
        notes="Low-mass event: 16,384 Hz GWOSC strain required to keep f_220(M_f, chi_f) <= 0.85 * f_Nyquist.",
    ),
    RingEventSpec(
        box_index=3,
        short_name="GW230927",
        common_name="GW230927_153832",
        gwosc_version_key="GW230927_153832-v2",
        catalog="GWTC-4.1",
        observing_run="O4a",
        gps_merger_s=1379864330.9,
        network_snr=20.3,
        mass_1_source_msun=21.7,
        mass_2_source_msun=16.6,
        chi_eff=0.03,
        final_mass_source_msun=36.5,
        redshift=0.23,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        doi="https://doi.org/10.7935/6xqf-ba54",
    ),
    RingEventSpec(
        box_index=4,
        short_name="GW250119",
        common_name="GW250119_190238",
        gwosc_version_key="GW250119_190238-v1",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1421348576.3,
        network_snr=21.3,
        mass_1_source_msun=11.54,
        mass_2_source_msun=9.95,
        chi_eff=0.09,
        final_mass_source_msun=20.56,
        redshift=0.07,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        recommended_sample_rate_hz=16384,
        strain_urls_16k_4096=(
            ("H1", 1421344768, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1420820480/H-H1_GWOSC_O4b_16KHZ_R1-1421344768-4096.hdf5"),
            ("L1", 1421344768, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1420820480/L-L1_GWOSC_O4b_16KHZ_R1-1421344768-4096.hdf5"),
            ("V1", 1421344768, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1420820480/V-V1_GWOSC_O4b_16KHZ_R1-1421344768-4096.hdf5"),
        ),
        doi="https://doi.org/10.7935/bk00-6a89",
        notes="Low-mass event: 16,384 Hz GWOSC strain required to keep f_220(M_f, chi_f) <= 0.85 * f_Nyquist.",
    ),
    RingEventSpec(
        box_index=5,
        short_name="GW241102",
        common_name="GW241102_124058",
        gwosc_version_key="GW241102_124058-v1",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1414586476.8,
        network_snr=21.7,
        mass_1_source_msun=10.9,
        mass_2_source_msun=8.0,
        chi_eff=0.06,
        final_mass_source_msun=18.1,
        redshift=0.08,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        recommended_sample_rate_hz=16384,
        strain_urls_16k_4096=(
            ("H1", 1414586368, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1414529024/H-H1_GWOSC_O4b_16KHZ_R1-1414586368-4096.hdf5"),
            ("L1", 1414586368, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1414529024/L-L1_GWOSC_O4b_16KHZ_R1-1414586368-4096.hdf5"),
            ("V1", 1414586368, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1414529024/V-V1_GWOSC_O4b_16KHZ_R1-1414586368-4096.hdf5"),
        ),
        doi="https://doi.org/10.7935/bk00-6a89",
        notes="Low-mass event: 16,384 Hz GWOSC strain required to keep f_220(M_f, chi_f) <= 0.85 * f_Nyquist.",
    ),
    RingEventSpec(
        box_index=6,
        short_name="GW231123",
        common_name="GW231123_135430",
        gwosc_version_key="GW231123_135430-v3",
        catalog="GWTC-4.1",
        observing_run="O4a",
        gps_merger_s=1384782888.7,
        network_snr=21.8,
        mass_1_source_msun=137.0,
        mass_2_source_msun=101.0,
        chi_eff=0.32,
        final_mass_source_msun=222.0,
        redshift=0.40,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        adjacent_noise_urls_4k_4096=(
            ("H1", 1384775680, "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/H-H1_GWOSC_O4a_4KHZ_R1-1384775680-4096.hdf5"),
            ("L1", 1384775680, "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/L-L1_GWOSC_O4a_4KHZ_R1-1384775680-4096.hdf5"),
            ("H1", 1384783872, "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/H-H1_GWOSC_O4a_4KHZ_R1-1384783872-4096.hdf5"),
            ("L1", 1384783872, "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/L-L1_GWOSC_O4a_4KHZ_R1-1384783872-4096.hdf5"),
        ),
        trap_flags=(TRAP8_HIGH_MASS_SPIN_MODEL_DISAGREEMENT,),
        doi="https://doi.org/10.7935/6xqf-ba54",
        notes=(
            "Trap 8: very high total mass and spin; published waveform models disagree; document single-model "
            "caveat or show two models. Adjacent 4096 s GWOSC files verified HTTP 200 to guarantee E3 N >= 2000 "
            "non-overlapping stretches at t_echo ~ 0.41-0.51 s."
        ),
    ),
    RingEventSpec(
        box_index=7,
        short_name="GW250813",
        common_name="GW250813_021200",
        gwosc_version_key="GW250813_021200-v1",
        catalog="GWTC-6.0",
        observing_run="O4c",
        gps_merger_s=1439086338.4,
        network_snr=21.8,
        mass_1_source_msun=34.2,
        mass_2_source_msun=28.8,
        chi_eff=-0.17,
        final_mass_source_msun=60.1,
        redshift=0.14,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        doi="https://doi.org/10.7935/mfe7-gm11",
    ),
    RingEventSpec(
        box_index=8,
        short_name="GW231206",
        common_name="GW231206_233901",
        gwosc_version_key="GW231206_233901-v2",
        catalog="GWTC-4.1",
        observing_run="O4a",
        gps_merger_s=1385941159.5,
        network_snr=21.9,
        mass_1_source_msun=37.6,
        mass_2_source_msun=28.5,
        chi_eff=-0.05,
        final_mass_source_msun=63.1,
        redshift=0.28,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        doi="https://doi.org/10.7935/6xqf-ba54",
    ),
    RingEventSpec(
        box_index=9,
        short_name="GW231028",
        common_name="GW231028_153006",
        gwosc_version_key="GW231028_153006-v2",
        catalog="GWTC-4.1",
        observing_run="O4a",
        gps_merger_s=1382542224.3,
        network_snr=22.4,
        mass_1_source_msun=94.0,
        mass_2_source_msun=59.0,
        chi_eff=0.45,
        final_mass_source_msun=144.0,
        redshift=0.68,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        doi="https://doi.org/10.7935/6xqf-ba54",
    ),
    RingEventSpec(
        box_index=10,
        short_name="GW251014",
        common_name="GW251014_113323",
        gwosc_version_key="GW251014_113323-v1",
        catalog="GWTC-6.0",
        observing_run="O4c",
        gps_merger_s=1444476821.4,
        network_snr=22.5,
        mass_1_source_msun=15.7,
        mass_2_source_msun=11.0,
        chi_eff=None,
        final_mass_source_msun=25.7,
        redshift=0.14,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        recommended_sample_rate_hz=16384,
        strain_urls_16k_4096=(
            ("H1", 1444474880, "https://gwosc.org/archive/data/O4c_16KHZ_R1/1443889152/H-H1_GWOSC_O4c_16KHZ_R1-1444474880-4096.hdf5"),
            ("L1", 1444474880, "https://gwosc.org/archive/data/O4c_16KHZ_R1/1443889152/L-L1_GWOSC_O4c_16KHZ_R1-1444474880-4096.hdf5"),
        ),
        doi="https://doi.org/10.7935/mfe7-gm11",
        notes="Low-mass event: 16,384 Hz GWOSC strain required to keep f_220 <= 0.85 * f_Nyquist; GWOSC chi_eff is None (guarded via get_effective_chi_eff).",
    ),
    RingEventSpec(
        box_index=11,
        short_name="GW250331",
        common_name="GW250331_013448",
        gwosc_version_key="GW250331_013448-v1",
        catalog="GWTC-6.0",
        observing_run="O4c",
        gps_merger_s=1427420106.4,
        network_snr=24.4,
        mass_1_source_msun=25.8,
        mass_2_source_msun=18.2,
        chi_eff=0.05,
        final_mass_source_msun=42.1,
        redshift=0.13,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        doi="https://doi.org/10.7935/mfe7-gm11",
    ),
    RingEventSpec(
        box_index=12,
        short_name="GW250701_231746",
        common_name="GW250701_231746",
        gwosc_version_key="GW250701_231746-v1",
        catalog="GWTC-6.0",
        observing_run="O4c",
        gps_merger_s=1435447084.9,
        network_snr=25.3,
        mass_1_source_msun=52.8,
        mass_2_source_msun=13.1,
        chi_eff=0.34,
        final_mass_source_msun=64.0,
        redshift=0.10,
        detectors=("L1",),
        strain_detectors_listed=("L1",),
        trap_flags=(TRAP7_SINGLE_DETECTOR,),
        doi="https://doi.org/10.7935/mfe7-gm11",
        notes="Trap 7: single-detector (L1 only) confirmed in GWOSC v2 and strain listing; anchored on L1 clock; q=4.03 <= 6.",
    ),
    RingEventSpec(
        box_index=13,
        short_name="GW250328",
        common_name="GW250328_054027",
        gwosc_version_key="GW250328_054027-v1",
        catalog="GWTC-6.0",
        observing_run="O4c",
        gps_merger_s=1427175645.4,
        network_snr=25.6,
        mass_1_source_msun=10.4,
        mass_2_source_msun=8.21,
        chi_eff=0.06,
        final_mass_source_msun=17.76,
        redshift=0.12,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        recommended_sample_rate_hz=16384,
        strain_urls_16k_4096=(
            ("H1", 1427173376, "https://gwosc.org/archive/data/O4c_16KHZ_R1/1427111936/H-H1_GWOSC_O4c_16KHZ_R1-1427173376-4096.hdf5"),
            ("L1", 1427173376, "https://gwosc.org/archive/data/O4c_16KHZ_R1/1427111936/L-L1_GWOSC_O4c_16KHZ_R1-1427173376-4096.hdf5"),
            ("V1", 1427173376, "https://gwosc.org/archive/data/O4c_16KHZ_R1/1427111936/V-V1_GWOSC_O4c_16KHZ_R1-1427173376-4096.hdf5"),
        ),
        doi="https://doi.org/10.7935/mfe7-gm11",
        notes="Low-mass event: 16,384 Hz GWOSC strain required to keep f_220(M_f, chi_f) <= 0.85 * f_Nyquist.",
    ),
    RingEventSpec(
        box_index=14,
        short_name="GW190521_074359",
        common_name="GW190521_074359",
        gwosc_version_key="GW190521_074359-v2",
        catalog="GWTC-2.1-confident",
        observing_run="O3a",
        gps_merger_s=1242459857.4,
        network_snr=25.9,
        mass_1_source_msun=43.4,
        mass_2_source_msun=33.4,
        chi_eff=0.10,
        final_mass_source_msun=72.6,
        redshift=0.21,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        trap_flags=(NOTE_IAS_O3A_ALT_VERSION,),
        doi="https://doi.org/10.7935/qf3a-3z67",
        notes=(
            "Reference parameters set to LVK GWTC-2.1-confident v2 (SNR 25.9, m1=43.4, m2=33.4, M_f=72.6 M_sun), "
            "moving box_index 11 -> 14 (shifting GW250331, GW250701_231746, GW250328 to boxes 11-13) and populating "
            "final_mass_source_msun. Alternative GWOSC latest version v3 is IAS-O3a (SNR 24.0, m1=43.0, m2=35.0, M_f=None)."
        ),
    ),
    RingEventSpec(
        box_index=15,
        short_name="GW150914",
        common_name="GW150914",
        gwosc_version_key="GW150914-v4",
        catalog="GWTC-2.1-confident",
        observing_run="O1",
        gps_merger_s=1126259462.4,
        network_snr=26.0,
        mass_1_source_msun=34.6,
        mass_2_source_msun=30.0,
        chi_eff=-0.04,
        final_mass_source_msun=61.5,
        redshift=0.10,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        is_rehearsal=True,
        already_publicly_analyzed=True,
        doi="https://doi.org/10.7935/qf3a-3z67",
        notes="Rehearsal event (R1); published area-law test in arXiv:2012.04486; box not truly closed.",
    ),
    RingEventSpec(
        box_index=16,
        short_name="GW240615",
        common_name="GW240615_113620",
        gwosc_version_key="GW240615_113620-v1",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1402486598.7,
        network_snr=26.4,
        mass_1_source_msun=34.0,
        mass_2_source_msun=26.4,
        chi_eff=-0.07,
        final_mass_source_msun=57.8,
        redshift=0.29,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        doi="https://doi.org/10.7935/bk00-6a89",
    ),
    RingEventSpec(
        box_index=17,
        short_name="GW200129",
        common_name="GW200129_065458",
        gwosc_version_key="GW200129_065458-v1",
        catalog="GWTC-3-confident",
        observing_run="O3b",
        gps_merger_s=1264316116.4,
        network_snr=26.8,
        mass_1_source_msun=34.5,
        mass_2_source_msun=29.0,
        chi_eff=0.11,
        final_mass_source_msun=60.2,
        redshift=0.18,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        catalog_glitch_in_window=True,
        include_in_primary_sum_by_default=False,
        include_in_e4_primary=False,
        trap_flags=(NOTE_GWOSC_L1_CBC_CAT2_VETO,),
        doi="https://doi.org/10.7935/b024-1886",
        notes=(
            "Pre-opening exclusion criterion (b): GWOSC v2 L1_CBC_CAT2/CAT3 vetoes L1 on "
            "[1264316116, 1264316124] spanning merger GPS 1264316116.4 in raw GWOSC strain "
            "(H1 and V1 pass CAT2/3); excluded from primary g_all and E4, shown on page with reason."
        ),
    ),
    RingEventSpec(
        box_index=18,
        short_name="GW240621",
        common_name="GW240621_195059",
        gwosc_version_key="GW240621_195059-v1",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1403034677.4,
        network_snr=28.2,
        mass_1_source_msun=36.8,
        mass_2_source_msun=29.7,
        chi_eff=None,
        final_mass_source_msun=62.9,
        redshift=0.23,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        trap_flags=(NOTE_GWTC5_HIGH_FREQ_SPURIOUS,),
        doi="https://doi.org/10.7935/bk00-6a89",
        notes=(
            "Adjudicated KEPT IN from opened arXiv:2607.19293 (test_ringdown.tex & test_qnmrf.tex): no catalog "
            "glitch veto; late-time (2,2,0) at t_> >= 10 t_Mf is self-consistent and IMR-consistent; early-time "
            "(4,4,0)-like high-frequency feature is noted as an unconfirmed possible non-Gaussian artifact (not "
            "supported in pSEOBNR). Marked NOTE_GWTC5_HIGH_FREQ_SPURIOUS with pre-registered sensitivity row; "
            "GWOSC chi_eff is None (guarded via get_effective_chi_eff)."
        ),
    ),
    RingEventSpec(
        box_index=19,
        short_name="GW230627",
        common_name="GW230627_015337",
        gwosc_version_key="GW230627_015337-v2",
        catalog="GWTC-4.1",
        observing_run="O4a",
        gps_merger_s=1371866035.8,
        network_snr=28.7,
        mass_1_source_msun=8.4,
        mass_2_source_msun=5.74,
        chi_eff=0.02,
        final_mass_source_msun=13.57,
        redshift=0.07,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        recommended_sample_rate_hz=16384,
        strain_urls_16k_4096=(
            ("H1", 1371865088, "https://gwosc.org/archive/data/O4a_16KHZ_R1/1371537408/H-H1_GWOSC_O4a_16KHZ_R1-1371865088-4096.hdf5"),
            ("L1", 1371865088, "https://gwosc.org/archive/data/O4a_16KHZ_R1/1371537408/L-L1_GWOSC_O4a_16KHZ_R1-1371865088-4096.hdf5"),
        ),
        doi="https://doi.org/10.7935/6xqf-ba54",
        notes="Low-mass event: 16,384 Hz GWOSC strain required to keep f_220(M_f, chi_f) <= 0.85 * f_Nyquist.",
    ),
    RingEventSpec(
        box_index=20,
        short_name="GW240925",
        common_name="GW240925_005809",
        gwosc_version_key="GW240925_005809-v2",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1411261108.0,
        network_snr=31.2,
        mass_1_source_msun=9.02,
        mass_2_source_msun=6.99,
        chi_eff=0.02,
        final_mass_source_msun=15.32,
        redshift=0.08,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        recommended_sample_rate_hz=16384,
        strain_urls_16k_4096=(
            ("H1", 1411260416, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1410334720/H-H1_GWOSC_O4b_16KHZ_R1-1411260416-4096.hdf5"),
            ("L1", 1411260416, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1410334720/L-L1_GWOSC_O4b_16KHZ_R1-1411260416-4096.hdf5"),
            ("V1", 1411260416, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1410334720/V-V1_GWOSC_O4b_16KHZ_R1-1411260416-4096.hdf5"),
        ),
        trap_flags=(TRAP4_H1_CALIBRATION_C01_VERIFIED, NOTE_L1_GLITCH_POST_1P4S),
        doi="https://doi.org/10.7935/bk00-6a89",
        notes=(
            "Low-mass event (16,384 Hz GWOSC strain required). Trap 4: arXiv:2605.11703 reports C00 H1 "
            "miscalibration (~20% amp, ~12 deg phase) corrected in C01 and in-situ verified (O4_Discovery_Papers "
            "v1 SNR 31.96; GWTC-5.0 v2 SNR 31.2). Also L1 25-50 Hz glitch 1.4-1.7 s after merger (vetoed from noise/echo windows)."
        ),
    ),
    RingEventSpec(
        box_index=21,
        short_name="GW241127",
        common_name="GW241127_061008",
        gwosc_version_key="GW241127_061008-v1",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1416723026.2,
        network_snr=31.3,
        mass_1_source_msun=63.8,
        mass_2_source_msun=20.8,
        chi_eff=-0.16,
        final_mass_source_msun=83.0,
        redshift=0.21,
        detectors=("H1", "L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        trap_flags=(NOTE_GWTC5_L1_LOW_FREQ_GLITCH_30HZ,),
        doi="https://doi.org/10.7935/bk00-6a89",
        notes=(
            "arXiv:2607.19293 (test_fti_tiger.tex & test_pSEOBNR.tex) notes a <30 Hz Livingston glitch near merger "
            "mitigated by a 30 Hz low-frequency cutoff in baseline GR analysis; kept in primary sum with 30 Hz "
            "high-pass / L1 sensitivity check."
        ),
    ),
    RingEventSpec(
        box_index=22,
        short_name="GW231226",
        common_name="GW231226_101520",
        gwosc_version_key="GW231226_101520-v2",
        catalog="GWTC-4.1",
        observing_run="O4a",
        gps_merger_s=1387620938.3,
        network_snr=34.7,
        mass_1_source_msun=40.2,
        mass_2_source_msun=35.1,
        chi_eff=-0.08,
        final_mass_source_msun=71.6,
        redshift=0.23,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        doi="https://doi.org/10.7935/6xqf-ba54",
    ),
    RingEventSpec(
        box_index=23,
        short_name="GW241011",
        common_name="GW241011_233834",
        gwosc_version_key="GW241011_233834-v2",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1412725133.0,
        network_snr=35.8,
        mass_1_source_msun=19.5,
        mass_2_source_msun=5.96,
        chi_eff=0.50,
        final_mass_source_msun=24.4,
        redshift=0.05,
        detectors=("H1", "V1"),
        strain_detectors_listed=("H1", "V1"),
        recommended_sample_rate_hz=16384,
        strain_urls_16k_4096=(
            ("H1", 1412722688, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1412431872/H-H1_GWOSC_O4b_16KHZ_R1-1412722688-4096.hdf5"),
            ("V1", 1412722688, "https://gwosc.org/archive/data/O4b_16KHZ_R1/1412431872/V-V1_GWOSC_O4b_16KHZ_R1-1412722688-4096.hdf5"),
        ),
        doi="https://doi.org/10.7935/bk00-6a89",
        notes="Low-mass event: 16,384 Hz GWOSC strain required to keep f_220(M_f, chi_f) <= 0.85 * f_Nyquist.",
    ),
    RingEventSpec(
        box_index=24,
        short_name="GW240920",
        common_name="GW240920_124024",
        gwosc_version_key="GW240920_124024-v1",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1410871242.9,
        network_snr=37.4,
        mass_1_source_msun=37.1,
        mass_2_source_msun=31.9,
        chi_eff=-0.04,
        final_mass_source_msun=65.6,
        redshift=0.21,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        doi="https://doi.org/10.7935/bk00-6a89",
    ),
    RingEventSpec(
        box_index=25,
        short_name="GW230814",
        common_name="GW230814_230901",
        gwosc_version_key="GW230814_230901-v3",
        catalog="GWTC-4.1",
        observing_run="O4a",
        gps_merger_s=1376089759.8,
        network_snr=43.0,
        mass_1_source_msun=33.7,
        mass_2_source_msun=28.2,
        chi_eff=-0.01,
        final_mass_source_msun=59.0,
        redshift=0.06,
        detectors=("L1",),
        strain_detectors_listed=("H1", "L1"),
        already_publicly_analyzed=True,
        trap_flags=(TRAP7_SINGLE_DETECTOR,),
        doi="https://doi.org/10.7935/6xqf-ba54",
        notes="Trap 7: single detector (L1 only in GWOSC v2; H1 file is non-observing). Area test published in arXiv:2509.03480.",
    ),
    RingEventSpec(
        box_index=26,
        short_name="GW250207",
        common_name="GW250207_115645",
        gwosc_version_key="GW250207_115645-v2",
        catalog="GWTC-6.0",
        observing_run="O4c",
        gps_merger_s=1422964623.3,
        network_snr=48.3,
        mass_1_source_msun=35.3,
        mass_2_source_msun=30.6,
        chi_eff=0.01,
        final_mass_source_msun=62.7,
        redshift=0.04,
        detectors=("L1", "V1"),
        strain_detectors_listed=("H1", "L1", "V1"),
        include_in_primary_sum_by_default=False,
        trap_flags=(TRAP4_H1_CALIBRATION_UNCERTAIN,),
        doi="https://doi.org/10.7935/mfe7-gm11",
        notes=(
            "Trap 4: H1 was thermally stabilizing without in-situ calibration (20% amp / 20 deg phase wide prior in "
            "arXiv:2605.11703, 2611.07023, 2610.11052). GWTC-6.0 v2 uses L1+V1 (SNR 48.3); O4_Discovery_Papers v1 "
            "uses H1+L1+V1 with wide H1 prior (SNR 68.91). Shown and marked; excluded from primary sum unless joint "
            "H1 calibration marginalization passes Stage 2 controls before freeze."
        ),
    ),
    RingEventSpec(
        box_index=27,
        short_name="GW250114",
        common_name="GW250114_082203",
        gwosc_version_key="GW250114_082203-v2",
        catalog="GWTC-5.0",
        observing_run="O4b",
        gps_merger_s=1420878141.2,
        network_snr=78.6,
        mass_1_source_msun=33.76,
        mass_2_source_msun=32.26,
        chi_eff=-0.03,
        final_mass_source_msun=62.9,
        redshift=0.09,
        detectors=("H1", "L1"),
        strain_detectors_listed=("H1", "L1"),
        already_publicly_analyzed=True,
        doi="https://doi.org/10.7935/bk00-6a89",
        notes="Loudest merger; opened LAST (box 27); published area-law test in arXiv:2509.08054 and R1 benchmark; box not truly closed.",
    ),
)


def get_event_by_name(name: str, catalog: Sequence[RingEventSpec] = FROZEN_CATALOG_27) -> RingEventSpec:
    """Look up a frozen RING event by exact `common_name` or `short_name`."""
    key = name.strip()
    for ev in catalog:
        if ev.common_name == key or ev.short_name == key:
            return ev
    raise KeyError(f"ring_unknown_event: {name!r} not in frozen RING catalog")


def get_effective_chi_eff(event: RingEventSpec, *, default: float = 0.0) -> float:
    """Safely return finite `chi_eff` (guarding `chi_eff=None` on GW251014 and GW240621)."""
    if not math.isfinite(float(default)) or abs(float(default)) > 1.0:
        raise ValueError(f"ring_invalid_chi_eff_default: {default!r}")
    if event.chi_eff is None:
        return float(default)
    val = float(event.chi_eff)
    if not math.isfinite(val) or abs(val) > 1.0:
        raise ValueError(f"ring_invalid_event_chi_eff: {event.common_name} chi_eff={event.chi_eff!r}")
    return val


def get_detector_frame_final_mass_msun(event: RingEventSpec) -> float:
    """Return `(1 + z) * M_f_source` [M_sun], failing closed if catalog final_mass_source_msun is missing."""
    if event.final_mass_source_msun is None or not math.isfinite(float(event.final_mass_source_msun)):
        raise ValueError(
            f"ring_missing_final_mass_source: {event.common_name} ({event.gwosc_version_key}) has no final_mass_source_msun"
        )
    mf_src = float(event.final_mass_source_msun)
    if mf_src <= 0.0:
        raise ValueError(f"ring_invalid_final_mass_source: {event.common_name} mf={mf_src}")
    z = 0.0 if event.redshift is None else float(event.redshift)
    if not math.isfinite(z) or z < 0.0:
        raise ValueError(f"ring_invalid_redshift: {event.common_name} z={z}")
    return mf_src * (1.0 + z)


def get_opening_order(
    catalog: Sequence[RingEventSpec] = FROZEN_CATALOG_27,
    *,
    include_rehearsal_first: bool = True,
    exclude_pre_opening: bool = False,
) -> list[RingEventSpec]:
    """Return the fixed opening order: rehearsal (GW150914) first if requested, then boxes 1..27 quietest-first."""
    ordered = sorted(catalog, key=lambda e: e.box_index)
    if exclude_pre_opening:
        ordered = [e for e in ordered if not classify_pre_opening_exclusion(e)[0]]
    if not include_rehearsal_first:
        return ordered
    rehearsals = [e for e in ordered if e.is_rehearsal]
    others = [e for e in ordered if not e.is_rehearsal]
    return rehearsals + others


def classify_pre_opening_exclusion(
    event: RingEventSpec,
    *,
    max_mass_ratio: float = RULE_MAX_MASS_RATIO_NRSUR7DQ4,
) -> tuple[bool, tuple[str, ...]]:
    """Fail-closed pre-opening exclusion classifier enforcing the 3 allowed RING-PLAN §3 reasons.

    Allowed pre-opening exclusion reasons (NEVER based on inspecting closed signal data):
      1. `NO_DETECTOR_STRAIN_DATA`: no active detectors or missing public strain files.
      2. `CATALOG_GLITCH_IN_ANALYSIS_WINDOW`: disturbance flagged by the catalog itself inside the window.
      3. `MASS_RATIO_EXCEEDS_NRSUR7DQ4_LIMIT`: `q = m1 / m2 > 6.0`.
    """
    if not math.isfinite(max_mass_ratio) or max_mass_ratio <= 1.0:
        raise ValueError(f"ring_invalid_max_mass_ratio: {max_mass_ratio}")
    reasons: list[str] = []
    if (not event.has_strain_data) or len(event.detectors) == 0:
        reasons.append(EXCLUSION_NO_STRAIN_DATA)
    if event.catalog_glitch_in_window:
        reasons.append(EXCLUSION_CATALOG_GLITCH)
    if event.mass_ratio_q > max_mass_ratio:
        reasons.append(EXCLUSION_MASS_RATIO_GT_6)
    return (len(reasons) > 0), tuple(reasons)


def fetch_gwosc_allevents(
    url: str = GWOSC_ALLEVENTS_URL,
    *,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Fetch live public GWOSC `allevents` JSON using Python stdlib (`urllib.request`)."""
    if not _GWOSC_URL_RE.match(url):
        raise ValueError(f"ring_untrusted_gwosc_url: {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": "PhysProof-R9-RingData/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def filter_gwosc_allevents(
    allevents_payload: dict[str, Any],
    *,
    min_snr: float = RULE_MIN_NETWORK_SNR,
    min_mass_msun: float = RULE_MIN_COMPONENT_MASS_MSUN,
    use_latest_version_only: bool = True,
    prefer_lvk_gwtc_over_ias: bool = True,
) -> list[dict[str, Any]]:
    """Reproduce the RING GWOSC rule deterministically from an `allevents` JSON payload.

    Returns matching events sorted quietest-first `(network_snr, common_name)`.
    When `prefer_lvk_gwtc_over_ias=True`, prefers official LVK `GWTC-*` catalog records over
    `IAS-*` community re-analyses when both pass the rule (e.g., `GW190521_074359-v2`
    `GWTC-2.1-confident` with `final_mass_source=72.6` over `IAS-O3a` `-v3` with `final_mass=None`).
    """
    if not isinstance(allevents_payload, dict) or not isinstance(allevents_payload.get("events"), dict):
        raise ValueError("ring_invalid_allevents_payload: missing 'events' dict")
    if not math.isfinite(min_snr) or min_snr <= 0.0:
        raise ValueError(f"ring_invalid_min_snr: {min_snr}")
    if not math.isfinite(min_mass_msun) or min_mass_msun <= 0.0:
        raise ValueError(f"ring_invalid_min_mass_msun: {min_mass_msun}")

    by_name: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for key, rec in allevents_payload["events"].items():
        if not isinstance(rec, dict):
            continue
        cname = str(rec.get("commonName") or key)
        by_name[cname].append((key, rec))

    def _passes(rec: dict[str, Any]) -> bool:
        snr = rec.get("network_matched_filter_snr")
        m1 = rec.get("mass_1_source")
        m2 = rec.get("mass_2_source")
        if snr is None or m1 is None or m2 is None:
            return False
        if not (math.isfinite(float(snr)) and math.isfinite(float(m1)) and math.isfinite(float(m2))):
            return False
        return float(snr) >= min_snr and float(m1) >= min_mass_msun and float(m2) >= min_mass_msun

    matched: list[dict[str, Any]] = []
    for cname, recs in by_name.items():
        recs_sorted = sorted(recs, key=lambda kv: (int(kv[1].get("version") or 0), kv[0]))
        if prefer_lvk_gwtc_over_ias:
            gwtc_recs = [kv for kv in recs_sorted if str(kv[1].get("catalog.shortName") or "").startswith("GWTC-")]
            if gwtc_recs:
                recs_sorted = gwtc_recs
        if use_latest_version_only:
            chosen_key, chosen = recs_sorted[-1]
            if not _passes(chosen):
                continue
        else:
            passing = [kv for kv in recs_sorted if _passes(kv[1])]
            if not passing:
                continue
            chosen_key, chosen = passing[-1]
        matched.append(
            {
                "common_name": cname,
                "gwosc_version_key": chosen_key,
                "catalog": chosen.get("catalog.shortName"),
                "version": int(chosen.get("version") or 0),
                "gps": float(chosen["GPS"]) if chosen.get("GPS") is not None else None,
                "network_snr": float(chosen["network_matched_filter_snr"]),
                "mass_1_source_msun": float(chosen["mass_1_source"]),
                "mass_2_source_msun": float(chosen["mass_2_source"]),
                "chi_eff": float(chosen["chi_eff"]) if chosen.get("chi_eff") is not None else None,
            }
        )

    matched.sort(key=lambda r: (r["network_snr"], r["common_name"]))
    return matched


def compare_against_frozen_catalog(
    live_events: Sequence[dict[str, Any]],
    *,
    frozen_catalog: Sequence[RingEventSpec] = FROZEN_CATALOG_27,
) -> dict[str, Any]:
    """Compare a live GWOSC rule query against `FROZEN_CATALOG_27`, reporting every difference."""
    frozen_by_name = {ev.common_name: ev for ev in frozen_catalog}
    live_by_name = {str(ev["common_name"]): ev for ev in live_events}

    missing = sorted(set(frozen_by_name) - set(live_by_name))
    extra = sorted(set(live_by_name) - set(frozen_by_name))
    snr_diffs: list[dict[str, Any]] = []
    mass_diffs: list[dict[str, Any]] = []
    version_diffs: list[dict[str, Any]] = []

    for cname in sorted(set(frozen_by_name) & set(live_by_name)):
        f_ev = frozen_by_name[cname]
        l_ev = live_by_name[cname]
        if abs(float(l_ev["network_snr"]) - f_ev.network_snr) > 1e-6:
            snr_diffs.append(
                {
                    "common_name": cname,
                    "frozen_snr": f_ev.network_snr,
                    "live_snr": float(l_ev["network_snr"]),
                }
            )
        if (
            abs(float(l_ev["mass_1_source_msun"]) - f_ev.mass_1_source_msun) > 1e-6
            or abs(float(l_ev["mass_2_source_msun"]) - f_ev.mass_2_source_msun) > 1e-6
        ):
            mass_diffs.append(
                {
                    "common_name": cname,
                    "frozen_masses": [f_ev.mass_1_source_msun, f_ev.mass_2_source_msun],
                    "live_masses": [float(l_ev["mass_1_source_msun"]), float(l_ev["mass_2_source_msun"])],
                }
            )
        if str(l_ev.get("gwosc_version_key") or "") != f_ev.gwosc_version_key:
            version_diffs.append(
                {
                    "common_name": cname,
                    "frozen_version": f_ev.gwosc_version_key,
                    "live_version": l_ev.get("gwosc_version_key"),
                }
            )

    exact_match = not (missing or extra or snr_diffs or mass_diffs or version_diffs)
    return {
        "exact_match": exact_match,
        "frozen_count": len(frozen_catalog),
        "live_count": len(live_events),
        "missing": missing,
        "extra": extra,
        "snr_diffs": snr_diffs,
        "mass_diffs": mass_diffs,
        "version_diffs": version_diffs,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_sha256(
    manifest: dict[str, Any],
    *,
    data_root: Path | None = None,
    require_files_present: bool = False,
) -> tuple[bool, list[str]]:
    """Fail-closed verifier for a local GWOSC strain data manifest JSON.

    Checks schema, GWOSC credit line, CC-BY-4.0 / zero-raw-in-git metadata, HTTPS gwosc.org URLs,
    valid 64-hex SHA-256 hashes on downloaded entries, zero PII/local home paths inside manifest
    strings, and (when `data_root` is provided) actual on-disk SHA-256 equality of downloaded files.
    """
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return False, ["ring_manifest_not_dict"]

    if manifest.get("schema") != "physproof-r9-ring-gwosc-manifest/v1":
        errors.append(f"ring_manifest_bad_schema: {manifest.get('schema')!r}")
    if manifest.get("zero_raw_data_in_git") is not True:
        errors.append("ring_manifest_missing_zero_raw_data_in_git_flag")
    if manifest.get("data_license_spdx") != GWOSC_DATA_LICENSE_SPDX:
        errors.append(f"ring_manifest_bad_license: {manifest.get('data_license_spdx')!r}")
    credit = str(manifest.get("gwosc_credit_line") or "")
    if "Gravitational Wave Open Science Center (gwosc.org)" not in credit or len(credit) < 200:
        errors.append("ring_manifest_missing_gwosc_credit_line")

    # Zero PII / local home paths inside manifest payload
    serialized = json.dumps(manifest, sort_keys=True)
    for hit in find_pii_or_local_paths(serialized):
        errors.append(f"ring_manifest_pii_violation: {hit}")

    events = manifest.get("events")
    if not isinstance(events, list) or len(events) == 0:
        errors.append("ring_manifest_empty_events")
        return False, errors

    seen_names: set[str] = set()
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            errors.append(f"ring_manifest_event_{idx}_not_dict")
            continue
        cname = str(ev.get("common_name") or "")
        if not cname or cname in seen_names:
            errors.append(f"ring_manifest_duplicate_or_missing_name: {cname!r}")
        seen_names.add(cname)
        if not ev.get("catalog") or not ev.get("gwosc_version_key"):
            errors.append(f"ring_manifest_missing_catalog_version: {cname}")
        files = ev.get("strain_files_4k_4096")
        if not isinstance(files, list) or len(files) == 0:
            errors.append(f"ring_manifest_no_strain_files: {cname}")
            continue
        all_file_lists = list(files)
        for extra_key in ("strain_files_16k_4096", "adjacent_noise_files_4k_4096"):
            extra_files = ev.get(extra_key)
            if extra_files is not None:
                if not isinstance(extra_files, list):
                    errors.append(f"ring_manifest_bad_{extra_key}: {cname}")
                else:
                    all_file_lists.extend(extra_files)
        for fobj in all_file_lists:
            url = str(fobj.get("url") or "")
            if not _GWOSC_URL_RE.match(url):
                errors.append(f"ring_manifest_untrusted_url: {cname} {url!r}")
            downloaded = bool(fobj.get("downloaded", False))
            sha = fobj.get("sha256")
            relpath = fobj.get("local_relpath")
            if downloaded:
                if not isinstance(sha, str) or not _SHA256_RE.match(sha):
                    errors.append(f"ring_manifest_invalid_sha256: {cname} {fobj.get('filename')!r}")
                if not isinstance(relpath, str) or not relpath or relpath.startswith("/") or ".." in Path(relpath).parts:
                    errors.append(f"ring_manifest_invalid_relpath: {cname} {relpath!r}")
                elif data_root is not None:
                    fpath = data_root / relpath
                    if not fpath.is_file():
                        errors.append(f"ring_manifest_missing_local_file: {relpath}")
                    else:
                        actual_sha = _file_sha256(fpath)
                        if actual_sha != sha:
                            errors.append(
                                f"ring_manifest_sha256_mismatch: {relpath} expected={sha} actual={actual_sha}"
                            )
            elif require_files_present:
                errors.append(f"ring_manifest_file_not_downloaded: {cname} {fobj.get('filename')!r}")

    return len(errors) == 0, errors
