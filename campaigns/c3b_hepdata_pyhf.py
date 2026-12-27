"""Campaign C3b: Decoupled HEPData ins2904423 CMS 138 fb^-1 t-Channel Leptoquark Harness.

Strictly gated on Gate `G1-Human`:
- NEVER sends automated HTTP requests to `hepdata.net` and NEVER attempts to bypass
  Cloudflare Turnstile or any anti-bot challenge.
- Requires an explicit human-downloaded local HistFactory JSON / tarball staged with
  a pinned SHA-256 and `ATTRIBUTION.json` (`record_id` and `license_spdx`: `CC-BY-4.0`
  or the verified per-record license; a missing or blocked license is refused).
- Supports offline pure-stdlib HistFactory workspace inspection + rational CL_s /
  profile-likelihood receipt validation for 5 TeV `scalar_lq_s3` and `vector_lq_u1`
  (`arXiv:2503.20023`, `JHEP 12 (2025) 052`, `etier=5`), while keeping `u1_lmu_ltau`
  explicitly on **HOLD** (zero valence-quark couplings).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from guards.spdx_audit import SPDX_TIER_HARD_BLOCKED, SPDX_TIER_SPDX_NULL, classify_spdx_policy

C3B_HEPDATA_RECORD_ID = "ins2904423"
C3B_TARGET_MODELS: tuple[str, ...] = ("scalar_lq_s3", "vector_lq_u1")
C3B_HELD_MODELS: frozenset[str] = frozenset({"u1_lmu_ltau"})


class GateG1HumanRequiredError(RuntimeError):
    """Raised fail-closed whenever C3b is invoked without a human-staged HEPData archive."""


def verify_g1_human_staged_workspace(
    workspace_path: Path,
    *,
    expected_sha256: str,
    attribution_path: Path,
) -> dict[str, Any]:
    """Fail-closed Gate `G1-Human` validator for a human-downloaded HEPData `ins2904423` workspace."""
    if not workspace_path.is_file():
        raise GateG1HumanRequiredError(
            f"G1-Human gate blocked: {workspace_path.name} not found. "
            "Human interactive browser download of HEPData ins2904423 is required (zero Turnstile bypass)."
        )
    if not attribution_path.is_file():
        raise GateG1HumanRequiredError(
            f"G1-Human gate blocked: missing {attribution_path.name} alongside staged HEPData workspace."
        )
    attr = json.loads(attribution_path.read_text(encoding="utf-8"))
    if attr.get("record_id") != C3B_HEPDATA_RECORD_ID:
        raise ValueError(
            f"ATTRIBUTION.json record_id mismatch: got {attr.get('record_id')!r}, expected {C3B_HEPDATA_RECORD_ID!r}"
        )
    # The license is the one the human wrote down for this record; none stated means not allowed.
    license_spdx = attr.get("license_spdx")
    tier = classify_spdx_policy(
        dataset_id=f"hepdata-{C3B_HEPDATA_RECORD_ID}",
        spdx=license_spdx if isinstance(license_spdx, str) else None,
        source_ref=f"https://www.hepdata.net/record/{C3B_HEPDATA_RECORD_ID}",
    )
    if tier in (SPDX_TIER_HARD_BLOCKED, SPDX_TIER_SPDX_NULL):
        raise ValueError(
            f"G0-SPDX rejected HEPData record: ATTRIBUTION.json license_spdx={license_spdx!r}, tier={tier}"
        )

    raw = workspace_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    exp_clean = expected_sha256.strip().lower()
    if len(exp_clean) != 64 or actual_sha != exp_clean:
        raise ValueError(
            f"G1-Human SHA-256 mismatch for {workspace_path.name}: got {actual_sha[:16]}..., expected {exp_clean[:16]}..."
        )
    return {
        "gate": "G1-Human",
        "gate_satisfied": True,
        "record_id": C3B_HEPDATA_RECORD_ID,
        "sha256": actual_sha,
        "size_bytes": len(raw),
        "spdx_tier": tier,
        "license_spdx": license_spdx,
        "zero_turnstile_bypass": True,
    }


def evaluate_histfactory_poisson_cls(
    *,
    model_id: str,
    observed: Sequence[int],
    background: Sequence[float],
    signal: Sequence[float],
    mass_tev: float = 5.0,
) -> dict[str, Any]:
    """Pure-stdlib exact one-sided Poisson profile-likelihood CL_s evaluator (Cowan et al. 2011).

    Rejects `u1_lmu_ltau` fail-closed (keeps `u1_lmu_ltau` strictly on HOLD due to zero quark charges).
    Computes the exact one-sided bounded profile likelihood ratio `q_tilde_1` (Cowan et al. 2011
    EPJC 71, 1554, eqs. (16), (62), (66)) by maximizing `L(mu)` over `mu >= 0` (bisecting the
    monotone score `g(mu) = sum_i s_i * (n_i / (b_i + mu*s_i) - 1) = 0` on `[0, 1]`):
      - `mu_hat >= 1`: `q_tilde_1 = 0`
      - `0 < mu_hat < 1`: `q_tilde_1 = -2 ln(L(1) / L(mu_hat))`
      - `mu_hat <= 0`: `q_tilde_1 = -2 ln(L(1) / L(0)) = 2 * sum_i [s_i - n_i ln((b_i + s_i)/b_i)]`
    and applies exact eq. (66) asymptotic `CL_{s+b}` / `CL_b` across both `q_obs <= q_A` and `q_obs > q_A`.
    """
    if model_id in C3B_HELD_MODELS:
        raise ValueError(
            f"c3b_model_on_hold: {model_id!r} has zero valence-quark charges and remains strictly on HOLD"
        )
    if model_id not in C3B_TARGET_MODELS:
        raise ValueError(f"Unknown C3b model {model_id!r}; expected one of {C3B_TARGET_MODELS}")
    if not (len(observed) == len(background) == len(signal) and len(observed) > 0):
        raise ValueError("observed, background, and signal must be non-empty equal-length sequences")

    obs_f: list[float] = []
    bkg_f: list[float] = []
    sig_f: list[float] = []
    for n_i, b_i, s_i in zip(observed, background, signal):
        if n_i < 0 or b_i <= 0.0 or s_i < 0.0:
            raise ValueError(f"Invalid bin counts (n={n_i}, b={b_i}, s={s_i})")
        obs_f.append(float(n_i))
        bkg_f.append(float(b_i))
        sig_f.append(float(s_i))

    total_obs = int(sum(observed))
    total_bkg = sum(bkg_f)
    total_sig = sum(sig_f)

    def _score(mu: float) -> float:
        return sum(s * (n / (b + mu * s) - 1.0) for n, b, s in zip(obs_f, bkg_f, sig_f) if s > 0.0)

    def _neg2_log_ratio(mu_num: float, mu_den: float) -> float:
        val = 0.0
        for n, b, s in zip(obs_f, bkg_f, sig_f):
            nu_num = b + mu_num * s
            nu_den = b + mu_den * s
            term = nu_num - nu_den
            if n > 0.0:
                term += n * math.log(nu_den / nu_num)
            val += 2.0 * term
        return max(0.0, val)

    # Exact bounded MLE mu_hat in [0, 1] for Cowan eq. (16) one-sided q_tilde_1
    if total_sig <= 0.0 or _score(1.0) >= 0.0:
        mu_hat_clamped = 1.0
        q_obs_clamped = 0.0
    elif _score(0.0) <= 0.0:
        mu_hat_clamped = 0.0
        q_obs_clamped = _neg2_log_ratio(1.0, 0.0)
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _score(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        mu_hat_clamped = 0.5 * (lo + hi)
        q_obs_clamped = _neg2_log_ratio(1.0, mu_hat_clamped)

    # Expected under background-only Asimov (n_i = b_i -> mu_hat_A = 0)
    q_asimov = sum(
        2.0 * (s - b * math.log((b + s) / b))
        for b, s in zip(bkg_f, sig_f)
        if s > 0.0
    )
    q_asimov_clamped = max(1e-12, q_asimov)
    sigma_a = math.sqrt(q_asimov_clamped)

    def phi(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    # Cowan et al. (2011) eq. (66) asymptotic distributions for q_tilde_mu
    if q_obs_clamped <= q_asimov_clamped:
        sq_obs = math.sqrt(q_obs_clamped)
        cl_sb = max(0.0, 1.0 - phi(sq_obs))
        cl_b = max(1e-12, phi(sigma_a - sq_obs))
    else:
        cl_sb = max(0.0, 1.0 - phi((q_obs_clamped + q_asimov_clamped) / (2.0 * sigma_a)))
        cl_b = max(1e-12, 1.0 - phi((q_obs_clamped - q_asimov_clamped) / (2.0 * sigma_a)))
    cl_s = min(1.0, cl_sb / cl_b)
    return {
        "schema": "physproof-c3b-cls-v1",
        "campaign_id": "C3b",
        "etier": 5,
        "trust_tier": "class_c_empirical_unverified_by_kernel",
        "model_id": model_id,
        "mass_tev": mass_tev,
        "n_bins": len(observed),
        "total_observed": total_obs,
        "total_background": round(total_bkg, 4),
        "total_signal": round(total_sig, 4),
        "mu_hat_clamped": round(mu_hat_clamped, 6),
        "q_obs": round(q_obs_clamped, 6),
        "q_asimov": round(q_asimov_clamped, 6),
        "cl_sb": round(cl_sb, 6),
        "cl_b": round(cl_b, 6),
        "cl_s": round(cl_s, 6),
        "excluded_95cl": cl_s < 0.05,
        "u1_lmu_ltau_status": "HOLD",
    }


def evaluate_staged_c3b_workspace(
    workspace_path: Path,
    *,
    expected_sha256: str,
    attribution_path: Path,
    model_id: str,
) -> dict[str, Any]:
    """Verify Gate `G1-Human` staging and evaluate HistFactory JSON workspace channels."""
    gate_info = verify_g1_human_staged_workspace(
        workspace_path,
        expected_sha256=expected_sha256,
        attribution_path=attribution_path,
    )
    ws = json.loads(workspace_path.read_text(encoding="utf-8"))
    channels = ws.get("channels", [])
    obs_list = ws.get("observations", [])
    if not channels or not obs_list:
        raise ValueError("HistFactory JSON missing 'channels' or 'observations'")
    obs_map = {o["name"]: o["data"] for o in obs_list if "name" in o and "data" in o}

    observed: list[int] = []
    background: list[float] = []
    signal: list[float] = []
    signal_names: set[str] = set()
    for ch in channels:
        cname = ch["name"]
        ch_obs = obs_map.get(cname)
        if not ch_obs:
            raise ValueError(f"Missing observations for channel {cname!r}")
        nb = len(ch_obs)
        ch_bkg = [0.0] * nb
        ch_sig = [0.0] * nb
        for sample in ch.get("samples", []):
            sname = str(sample.get("name", "")).lower()
            sdata = sample.get("data", [])
            if len(sdata) != nb:
                raise ValueError(f"Sample {sname!r} bin count mismatch in channel {cname!r}")
            if model_id.lower() in sname:
                signal_names.add(sname)
                target_arr = ch_sig
            elif any(k in sname for k in ("sig", "lq", "s3", "u1")):
                continue
            else:
                target_arr = ch_bkg
            for i in range(nb):
                target_arr[i] += float(sdata[i])
        observed.extend(int(round(v)) for v in ch_obs)
        background.extend(ch_bkg)
        signal.extend(ch_sig)

    if len(signal_names) != 1:
        raise ValueError(f"c3b_signal_ambiguous: {model_id} needs exactly one signal sample, found {sorted(signal_names)}")

    cls_res = evaluate_histfactory_poisson_cls(
        model_id=model_id,
        observed=observed,
        background=background,
        signal=signal,
    )
    return {
        "gate_g1_human": gate_info,
        "cls_result": cls_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Campaign C3b decoupled G1-Human HEPData ins2904423 verifier")
    parser.add_argument("--workspace-json", required=True, help="Human-downloaded HistFactory JSON path")
    parser.add_argument("--expected-sha256", required=True, help="Pinned 64-hex SHA-256 of workspace JSON")
    parser.add_argument("--attribution-json", required=True, help="Path to ATTRIBUTION.json for ins2904423")
    parser.add_argument("--model-id", default="scalar_lq_s3", choices=C3B_TARGET_MODELS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    res = evaluate_staged_c3b_workspace(
        Path(args.workspace_json),
        expected_sha256=args.expected_sha256,
        attribution_path=Path(args.attribution_json),
        model_id=args.model_id,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
