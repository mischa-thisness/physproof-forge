"""Stdlib Metrology Adapters (PDG 2026.0, HEPData 1.0.1, HS3, CODATA 2022, BIPM GUM/D-SI)
& Justification Logic (`t : F` / `isCounter` AGM Defeaters) -> Canonical `.edag` v0.1.

Strictly Python >= 3.10 standard library ONLY (`pyproject.toml` `dependencies = []`
enforced by `guards/spdx_audit.py`; `kernel_authority = 0`). Optional `pyhf` execution
is strictly out-of-process subprocess invocation when explicitly requested.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

KERNEL_AUTHORITY_METROLOGY = 0
EDAG_SCHEMA_V01 = "noetheron-edag/v0.1"


@dataclass(frozen=True)
class MetrologyMeasurement:
    source_standard: str
    record_id: str
    quantity_name: str
    unit_dsi: str
    value_rat: tuple[int, int]
    uncertainty_rat: tuple[int, int]
    cal_ancestors: tuple[str, ...]
    doi: str
    cov_block_id: str = ""
    extra_meta: tuple[tuple[str, str], ...] = ()

    def value_fraction(self) -> Fraction:
        return Fraction(self.value_rat[0], self.value_rat[1])

    def uncertainty_fraction(self) -> Fraction:
        return Fraction(self.uncertainty_rat[0], self.uncertainty_rat[1])


@dataclass(frozen=True)
class JustificationClaim:
    """Justification Logic `t : F` entry (`DR-20261220-4B50` / Artemov LP + AGM defeaters)."""

    claim_id: str
    term_t: str
    formula_f: str
    source_standard: str
    epistemic_class: str  # "CLASS_A" | "CLASS_C" | "QUARANTINED_BRANCH"
    cal_ancestors: tuple[str, ...]
    edag_sha256: str


@dataclass(frozen=True)
class AgmDefeater:
    """AGM belief-revision defeater (`isCounter`) targeting a Justification Logic claim."""

    defeater_id: str
    target_claim_id: str
    is_counter: bool
    tension_sigma: float
    reason: str
    evidence_doi: str


# ---------------------------------------------------------------------------
# 1. PDG 2026.0 Adapter (JSON / API-compatible stdlib parser)
# ---------------------------------------------------------------------------
def parse_pdg_2026_record(doc: dict[str, Any]) -> MetrologyMeasurement:
    """Parse a PDG 2026.0 JSON particle/parameter summary into exact rational metrology."""
    pid = str(doc.get("pdgid") or doc.get("id") or "").strip()
    if not pid:
        raise ValueError("PDG 2026.0 record missing pdgid")
    val_str = str(doc["value"])
    unc_str = str(doc.get("error_positive") or doc.get("error") or doc["uncertainty"])
    val_f = Fraction(val_str)
    unc_f = Fraction(unc_str)
    if unc_f <= 0:
        raise ValueError(f"PDG record {pid} must have strictly positive uncertainty")
    return MetrologyMeasurement(
        source_standard="PDG-2026.0",
        record_id=pid,
        quantity_name=str(doc.get("description") or doc.get("name") or pid),
        unit_dsi=str(doc.get("unit") or "1"),
        value_rat=(val_f.numerator, val_f.denominator),
        uncertainty_rat=(unc_f.numerator, unc_f.denominator),
        cal_ancestors=tuple(str(x) for x in (doc.get("cal_ancestors") or [f"PDG-2026.0:{pid}"])),
        doi=str(doc.get("doi") or "10.1093/ptep/ptac097"),
    )


# ---------------------------------------------------------------------------
# 2. HEPData 1.0.1 Adapter (Independent/Dependent variable JSON/table schema)
# ---------------------------------------------------------------------------
def parse_hepdata_101_table(doc: dict[str, Any]) -> list[MetrologyMeasurement]:
    """Parse a HEPData 1.0.1 JSON table into exact rational bin measurements."""
    doi = str(doc.get("doi") or "").strip()
    if not doi:
        raise ValueError("HEPData 1.0.1 table missing DOI")
    dep_vars = doc.get("dependent_variables") or []
    if not dep_vars:
        raise ValueError("HEPData 1.0.1 table has no dependent_variables")
    out: list[MetrologyMeasurement] = []
    for vi, dv in enumerate(dep_vars):
        hdr = dv.get("header") or {}
        qname = str(hdr.get("name") or f"dep_{vi}")
        units = str(hdr.get("units") or "1")
        for bi, row in enumerate(dv.get("values") or []):
            val_f = Fraction(str(row["value"]))
            errs = row.get("errors") or []
            tot_var = Fraction(0)
            for err in errs:
                if "symerror" in err:
                    e = Fraction(str(err["symerror"]))
                    tot_var += e * e
                elif "asymerror" in err:
                    hi = abs(Fraction(str(err["asymerror"]["plus"])))
                    lo = abs(Fraction(str(err["asymerror"]["minus"])))
                    e = max(hi, lo)
                    tot_var += e * e
            if tot_var <= 0:
                raise ValueError(f"HEPData bin {vi}:{bi} missing positive error")
            # Conservative outward rational sqrt bound (6 decimal digits)
            sigma_f = Fraction(math.ceil(math.sqrt(float(tot_var)) * 1_000_000), 1_000_000)
            out.append(
                MetrologyMeasurement(
                    source_standard="HEPData-1.0.1",
                    record_id=f"{doi}#var{vi}_bin{bi}",
                    quantity_name=qname,
                    unit_dsi=units,
                    value_rat=(val_f.numerator, val_f.denominator),
                    uncertainty_rat=(sigma_f.numerator, sigma_f.denominator),
                    cal_ancestors=(f"HEPData-1.0.1:{doi}",),
                    doi=doi,
                )
            )
    return out


# ---------------------------------------------------------------------------
# 3. HS3 (HEP Statistics Serialization Standard) + Optional Out-of-Process pyhf
# ---------------------------------------------------------------------------
def parse_hs3_workspace(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate and extract exact likelihood metadata from an HS3 JSON workspace."""
    meta = doc.get("metadata") or {}
    version = str(meta.get("hs3_version") or doc.get("hs3_version") or "")
    if not version:
        raise ValueError("HS3 document missing metadata.hs3_version")
    distributions = doc.get("distributions") or []
    data = doc.get("data") or []
    if not distributions or not data:
        raise ValueError("HS3 workspace must contain non-empty distributions and data")
    return {
        "source_standard": f"HS3-{version}",
        "distributions_count": len(distributions),
        "data_channels": len(data),
        "parameter_points": len(doc.get("parameter_points") or []),
        "workspace_sha256": hashlib.sha256(
            json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def run_optional_pyhf_out_of_process(spec_path: Path, *, timeout_s: float = 30.0) -> dict[str, Any]:
    """Optional out-of-process `pyhf` invocation (zero in-process third-party import)."""
    code = (
        "import json, sys; import pyhf; "
        "spec = json.load(open(sys.argv[1], encoding='utf-8')); "
        "ws = pyhf.Workspace(spec); model = ws.model(); "
        "print(json.dumps({'ok': True, 'pyhf_version': pyhf.__version__, 'channels': len(model.config.channels)}))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code, str(spec_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "available": False, "reason": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "available": False, "reason": (proc.stderr or proc.stdout).strip()[:200]}
    return json.loads(proc.stdout.strip())


# ---------------------------------------------------------------------------
# 4. NIST CODATA 2022 Exact Covariance Block Adapter
# ---------------------------------------------------------------------------
def parse_codata_2022_covariance(doc: dict[str, Any]) -> dict[str, Any]:
    """Parse exact rational CODATA 2022 constant values & pairwise correlation block."""
    names = list(doc.get("constants") or [])
    vals = [Fraction(str(v)) for v in (doc.get("values") or [])]
    uncs = [Fraction(str(u)) for u in (doc.get("uncertainties") or [])]
    corr = doc.get("correlation_matrix") or []
    n = len(names)
    if n == 0 or len(vals) != n or len(uncs) != n or len(corr) != n:
        raise ValueError("CODATA 2022 covariance block dimension mismatch")
    for i in range(n):
        if uncs[i] <= 0:
            raise ValueError(f"CODATA constant {names[i]} has non-positive uncertainty")
        if len(corr[i]) != n:
            raise ValueError("CODATA correlation matrix not square")
        if Fraction(str(corr[i][i])) != 1:
            raise ValueError(f"CODATA correlation diagonal [{i},{i}] != 1")
        for j in range(n):
            cij = Fraction(str(corr[i][j]))
            cji = Fraction(str(corr[j][i]))
            if cij != cji or abs(cij) > 1:
                raise ValueError(f"CODATA correlation matrix invalid at ({i},{j})")
    cov_rat = [
        [
            [
                (uncs[i] * uncs[j] * Fraction(str(corr[i][j]))).numerator,
                (uncs[i] * uncs[j] * Fraction(str(corr[i][j]))).denominator,
            ]
            for j in range(n)
        ]
        for i in range(n)
    ]
    return {
        "source_standard": "NIST-CODATA-2022",
        "constants": names,
        "values_rat": [[v.numerator, v.denominator] for v in vals],
        "uncertainties_rat": [[u.numerator, u.denominator] for u in uncs],
        "covariance_rat": cov_rat,
    }


# ---------------------------------------------------------------------------
# 5. BIPM GUM / 2025 Digital SI (D-SI) Adapter -> Canonical .edag v0.1
# ---------------------------------------------------------------------------
def parse_bipm_dsi_quantity(doc: dict[str, Any]) -> MetrologyMeasurement:
    """Parse a 2025 BIPM Digital SI (D-SI) / GUM quantity record into exact rationals."""
    unit = str(doc.get("si:unit") or doc.get("unit") or "").strip()
    if not unit:
        raise ValueError("BIPM D-SI quantity missing si:unit")
    val_f = Fraction(str(doc.get("si:value") if "si:value" in doc else doc["value"]))
    eu = doc.get("si:expandedUnc") or doc.get("expandedUnc") or {}
    unc_raw = eu.get("si:uncertainty") if isinstance(eu, dict) and "si:uncertainty" in eu else doc.get("uncertainty")
    if unc_raw is None:
        raise ValueError("BIPM D-SI quantity missing uncertainty")
    unc_f = Fraction(str(unc_raw))
    k_cov = Fraction(str(eu.get("si:coverageFactor", "1") if isinstance(eu, dict) else "1"))
    if unc_f <= 0 or k_cov <= 0:
        raise ValueError("BIPM D-SI uncertainty and coverageFactor must be > 0")
    std_unc = unc_f / k_cov
    return MetrologyMeasurement(
        source_standard="BIPM-GUM-DSI-2025",
        record_id=str(doc.get("si:label") or doc.get("label") or "dsi-quantity"),
        quantity_name=str(doc.get("si:label") or doc.get("label") or "dsi-quantity"),
        unit_dsi=unit,
        value_rat=(val_f.numerator, val_f.denominator),
        uncertainty_rat=(std_unc.numerator, std_unc.denominator),
        cal_ancestors=tuple(str(x) for x in (doc.get("cal_ancestors") or ["BIPM-SI-2019"])),
        doi=str(doc.get("doi") or "10.59161/CGPM2018RES1E"),
    )


def emit_metrology_edag_and_jl(
    measurements: Sequence[MetrologyMeasurement],
    *,
    branched_pairs: Sequence[tuple[MetrologyMeasurement, MetrologyMeasurement, str]] = (),
    quarantine_threshold_sigma: float = 3.0,
) -> dict[str, Any]:
    """Emit canonical `.edag` v0.1 payloads + Justification Logic `t : F` claims & AGM defeaters."""
    edag_nodes: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    defeaters: list[dict[str, Any]] = []

    for m in measurements:
        node = {
            "schema": EDAG_SCHEMA_V01,
            "source_standard": m.source_standard,
            "record_id": m.record_id,
            "quantity_name": m.quantity_name,
            "unit_dsi": m.unit_dsi,
            "value_rat": list(m.value_rat),
            "uncertainty_rat": list(m.uncertainty_rat),
            "cal_ancestors": list(m.cal_ancestors),
            "doi": m.doi,
        }
        node_sha = hashlib.sha256(
            json.dumps(node, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        node["edag_sha256"] = node_sha
        edag_nodes.append(node)
        claims.append(
            {
                "claim_id": f"jl:{m.record_id}",
                "term_t": f"metrology({m.source_standard}, sha256:{node_sha[:16]})",
                "formula_f": f"{m.quantity_name} = {m.value_rat[0]}/{m.value_rat[1]} +/- {m.uncertainty_rat[0]}/{m.uncertainty_rat[1]} [{m.unit_dsi}]",
                "source_standard": m.source_standard,
                "epistemic_class": "CLASS_A" if m.doi else "CLASS_C",
                "cal_ancestors": list(m.cal_ancestors),
                "edag_sha256": node_sha,
            }
        )

    for m_a, m_b, branch_label in branched_pairs:
        va, vb = m_a.value_fraction(), m_b.value_fraction()
        sa, sb = m_a.uncertainty_fraction(), m_b.uncertainty_fraction()
        z2 = (va - vb) * (va - vb) / (sa * sa + sb * sb)
        sigma = math.sqrt(float(z2))
        is_counter = sigma > quarantine_threshold_sigma
        defeaters.append(
            {
                "defeater_id": f"agm-defeater:{branch_label}",
                "target_claim_id": f"jl:{m_a.record_id}",
                "rival_claim_id": f"jl:{m_b.record_id}",
                "branch_label": branch_label,
                "isCounter": is_counter,
                "quarantined_branch": is_counter,
                "tension_z2_rat": [z2.numerator, z2.denominator],
                "tension_sigma": round(sigma, 4),
                "reason": (
                    f"{branch_label} discrepancy {sigma:.2f}sigma > {quarantine_threshold_sigma:.1f}sigma -> BranchedConstant quarantine"
                    if is_counter
                    else f"{branch_label} agreement {sigma:.2f}sigma <= {quarantine_threshold_sigma:.1f}sigma (consistent control)"
                ),
                "evidence_dois": [m_a.doi, m_b.doi],
            }
        )

    return {
        "schema": EDAG_SCHEMA_V01,
        "kernel_authority": KERNEL_AUTHORITY_METROLOGY,
        "edag_nodes": edag_nodes,
        "justification_logic": {
            "claims": claims,
            "defeaters": defeaters,
        },
    }


def build_canonical_wave1c_metrology_bundle() -> dict[str, Any]:
    """Build the canonical Wave 1C 5-standard metrology + AGM defeater bundle."""
    pdg_tau_bottle = parse_pdg_2026_record(
        {
            "pdgid": "S017T_BOTTLE",
            "name": "neutron_lifetime_bottle_UCNtau",
            "value": "877.75",
            "uncertainty": "0.36",
            "unit": "\\second",
            "cal_ancestors": ["UCNtau-LANL-2021"],
            "doi": "10.1103/PhysRevLett.127.162501",
        }
    )
    pdg_tau_beam = parse_pdg_2026_record(
        {
            "pdgid": "S017T_BEAM",
            "name": "neutron_lifetime_beam_NIST",
            "value": "887.7",
            "uncertainty": "2.2",
            "unit": "\\second",
            "cal_ancestors": ["NIST-Beam-2013"],
            "doi": "10.1103/PhysRevLett.111.222501",
        }
    )
    dsi_rb87 = parse_bipm_dsi_quantity(
        {
            "si:label": "alpha_inv_Rb87_Morel2020",
            "si:value": "137.035999206",
            "si:unit": "\\one",
            "si:expandedUnc": {"si:uncertainty": "0.000000011", "si:coverageFactor": "1"},
            "cal_ancestors": ["LKB-Rb87-2020"],
            "doi": "10.1038/s41586-020-2964-7",
        }
    )
    dsi_cs133 = parse_bipm_dsi_quantity(
        {
            "si:label": "alpha_inv_Cs133_Parker2018",
            "si:value": "137.035999046",
            "si:unit": "\\one",
            "si:expandedUnc": {"si:uncertainty": "0.000000027", "si:coverageFactor": "1"},
            "cal_ancestors": ["Berkeley-Cs133-2018"],
            "doi": "10.1126/science.aap7706",
        }
    )
    dsi_amu_exp = parse_bipm_dsi_quantity(
        {
            "si:label": "a_mu_FNAL_2025",
            "si:value": "0.001165920705",
            "si:unit": "\\one",
            "si:expandedUnc": {"si:uncertainty": "0.000000000148", "si:coverageFactor": "1"},
            "cal_ancestors": ["FNAL-g2-2025"],
            "doi": "10.1103/PhysRevLett.135.101802",
        }
    )
    dsi_amu_wp25 = parse_bipm_dsi_quantity(
        {
            "si:label": "a_mu_SM_WP25",
            "si:value": "0.00116592033",
            "si:unit": "\\one",
            "si:expandedUnc": {"si:uncertainty": "0.00000000062", "si:coverageFactor": "1"},
            "cal_ancestors": ["Muong2-Theory-WP25"],
            "doi": "10.1016/j.physrep.2025.05.001",
        }
    )
    hep_bins = parse_hepdata_101_table(
        {
            "doi": "10.17182/hepdata.144925.v1/t1",
            "dependent_variables": [
                {
                    "header": {"name": "sigma(e+e- -> pi+pi-)", "units": "nb"},
                    "values": [
                        {"value": "1342.0", "errors": [{"symerror": "9.4"}, {"asymerror": {"plus": "6.1", "minus": "-5.8"}}]}
                    ],
                }
            ],
        }
    )
    hs3_info = parse_hs3_workspace(
        {
            "metadata": {"hs3_version": "0.2.0"},
            "distributions": [{"name": "cms_dimuon_bgfree_poisson", "type": "poisson_dist"}],
            "data": [{"name": "cms_run2012_doublemu", "contents": [42, 19, 7]}],
            "parameter_points": [{"name": "null_bg_only", "parameters": [{"name": "mu", "value": 0.0}]}],
        }
    )
    codata_cov = parse_codata_2022_covariance(
        {
            "constants": ["alpha_inv", "m_e_over_m_p"],
            "values": ["137.035999177", "0.0005446170214889"],
            "uncertainties": ["0.000000021", "0.0000000000000094"],
            "correlation_matrix": [["1", "0.0012"], ["0.0012", "1"]],
        }
    )
    bundle = emit_metrology_edag_and_jl(
        [pdg_tau_bottle, pdg_tau_beam, dsi_rb87, dsi_cs133, dsi_amu_exp, dsi_amu_wp25, *hep_bins],
        branched_pairs=[
            (dsi_rb87, dsi_cs133, "Rb87_vs_Cs133_alpha_inv"),
            (pdg_tau_bottle, pdg_tau_beam, "UCNtau_Bottle_vs_NIST_Beam_tau_n"),
            (dsi_amu_exp, dsi_amu_wp25, "FNAL2025_vs_WP25_muon_g2_control"),
        ],
    )
    bundle["hs3_workspace"] = hs3_info
    bundle["codata_2022_covariance"] = codata_cov
    return bundle
