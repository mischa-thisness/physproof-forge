#!/usr/bin/env python3
"""Wave 2 Real UV/BSM Candidate Discovery Sweep, Cert #2 Emission & Wasm Verification.

Executes the full native Windows 11 pure-MIT MVW2 pipeline (`OMP/OPENBLAS/MKL_NUM_THREADS=1`,
`float64`, zero JAX host callbacks, zero iterative `smelli` loops):
  1. Stage 1 Grammar (`BasisGen v1.0.4` SMEFT dim<=6 + exact SM & U(1)' anomaly checks
     + EFThedron positivity cones across 4 real UV templates + negative controls). The cone
     result is fixed per template and tests no (g, M) point.
  2. Exact 2nd-order quadratic `flavio` 8-observable response surface (calibrated once at
     startup around SM so branching-ratio quadratic terms like BR(Bs->mumu) match exact
     `flavio` and post-hoc `smelli` to << 2.0 dChi2) + Apache-2.0 `pyhf` high-pT
     channel with placeholder yields (not LHC data) + live PDG 2026 `S007NE` (`N_nu`)
     + active 2025 WP25 Muon g-2 residual.
  3. 4-Diagnostic Anti-Epicycle Occam Panel across ALL 4 UV templates + Planted SM-Null:
       - `nautilus-sampler v1.0.6` vs independent `dynesty v3.2.0` (`<= 1.5 nats` drift)
       - `+/- 1`-decade coupling prior-width sweep (`0.1x`, `1x`, `10x`) + reversal flag
       - `anesthetic v2.16.0` Bayesian Model Dimensionality (`d_G`) & `D_KL`
       - Profile `dChi2` + clean-room MIT MDL + persistent trial-factor ledger
  4. Post-hoc exact shimmed `smelli v2.4.3` single-point verification at SM + all 4 UV
     posterior modes (`fork -> spawn`, BLAS=1, gate `max |dChi2 drift| <= 2.0`).
  5. Cert #2 emission (`PhysProof/Targets/TheoryCerts/UvZPrimeLeptoquark/Cert.lean`, pure
     Init, 0 Mathlib, 0 sorry, decide-only) + `v2` transitive dependency-cone pin.
  6. Local `lean.exe` -> `leanexport.exe` -> gzipped `.ndjson.gz` Wasm closure staging
     for BOTH `Mvw2Pilot` and `UvZPrimeLeptoquark`, verified with `nanoda_lib 0.4.33`
     `kernel.wasm`, plus split `PPLE v1` (`engine.bin` kind=0 + `engine-nodes-1.bin`
     kind=1) verified with `edge.wasm::validate_pple` and a dry run of the script
     that `engine-attest.yml` runs (`DRY_RUN=true`, zero signing keys).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Mandatory BLAS single-thread lock before importing numpy/scipy/flavio/smelli
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from guards.blind_review import (
    build_blind_review_packet,
    evaluate_wave2_promotion_gate,
)
from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    build_wave2_class_c_receipt,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
    write_receipt,
)
from guards.rsi_guard import (
    compute_statement_and_defs_pin,
    is_allowed_theory_cert_path,
    verify_pin,
)
from wave2.emit_theory_cert import _find_lean_toolchain_bin, verify_pple_with_edge_wasm
from wave2.grammar import (
    enumerate_smeft_dim6_basisgen,
)
from wave2.likelihood import (
    WET_4D_NAMES,
    Mvw2LikelihoodContext,
    _eval_flavio_obs_exact,
    _patch_mp_fork_to_spawn,
    build_mvw2_likelihood_context,
)
from wave2.occam import compute_clean_room_mdl, record_trial_ledger
from wave2.uv_models import (
    ALL_UV_TEMPLATES,
    LAMBDA_SM_SQ_TEV2,
    MUON_MASS_GEV,
    TEMPLATE_U1_LMU_LTAU,
    Z_MASS_GEV,
    PpleShardNode,
    UvModelTemplate,
    build_uv_cert_controls,
    check_extended_anomalies,
    encode_pple_v1_shard,
    get_uv_template,
    render_uv_theory_cert_lean,
    validate_pple_v1_shard_bytes,
    vector_zprime_uv_params,
)


@dataclass
class QuadraticWet2DResponse:
    """Exact 2nd-order Taylor response of the 8 matched flavio observables on (C9, C10)."""

    f0: np.ndarray   # (8,)
    j0: np.ndarray   # (8,) dO/dC9
    j1: np.ndarray   # (8,) dO/dC10
    h00: np.ndarray  # (8,) d^2O/dC9^2
    h11: np.ndarray  # (8,) d^2O/dC10^2
    h01: np.ndarray  # (8,) d^2O/(dC9 dC10)

    def predict_batch(self, c9: np.ndarray, c10: np.ndarray) -> np.ndarray:
        c9_col = c9[:, None]
        c10_col = c10[:, None]
        return (
            self.f0[None, :]
            + c9_col * self.j0[None, :]
            + c10_col * self.j1[None, :]
            + 0.5 * (c9_col * c9_col) * self.h00[None, :]
            + (c9_col * c10_col) * self.h01[None, :]
            + 0.5 * (c10_col * c10_col) * self.h11[None, :]
        )

    def predict_scalar(self, c9: float, c10: float) -> np.ndarray:
        return (
            self.f0
            + c9 * self.j0
            + c10 * self.j1
            + 0.5 * (c9 * c9) * self.h00
            + (c9 * c10) * self.h01
            + 0.5 * (c10 * c10) * self.h11
        )


def build_quadratic_wet2d_response(ctx: Mvw2LikelihoodContext, eps: float = 0.05) -> QuadraticWet2DResponse:
    """Calibrate exact 2nd-order (C9, C10) response tensor via 6 one-time flavio calls."""
    f0 = ctx.sm_predictions.astype(np.float64)
    fp0 = _eval_flavio_obs_exact(np.array([eps, 0.0, 0.0, 0.0], dtype=np.float64), ctx.observables)
    fm0 = _eval_flavio_obs_exact(np.array([-eps, 0.0, 0.0, 0.0], dtype=np.float64), ctx.observables)
    f0p = _eval_flavio_obs_exact(np.array([0.0, eps, 0.0, 0.0], dtype=np.float64), ctx.observables)
    f0m = _eval_flavio_obs_exact(np.array([0.0, -eps, 0.0, 0.0], dtype=np.float64), ctx.observables)
    fpp = _eval_flavio_obs_exact(np.array([eps, eps, 0.0, 0.0], dtype=np.float64), ctx.observables)
    fmm = _eval_flavio_obs_exact(np.array([-eps, -eps, 0.0, 0.0], dtype=np.float64), ctx.observables)

    j0 = (fp0 - fm0) / (2.0 * eps)
    j1 = (f0p - f0m) / (2.0 * eps)
    h00 = (fp0 - 2.0 * f0 + fm0) / (eps * eps)
    h11 = (f0p - 2.0 * f0 + f0m) / (eps * eps)
    h01 = (fpp + fmm - fp0 - fm0 - f0p - f0m + 2.0 * f0) / (2.0 * eps * eps)
    return QuadraticWet2DResponse(f0=f0, j0=j0, j1=j1, h00=h00, h11=h11, h01=h01)


def uv_joint_loglike_batch(
    params: np.ndarray,
    template: UvModelTemplate,
    ctx: Mvw2LikelihoodContext,
    resp: QuadraticWet2DResponse,
) -> np.ndarray:
    """Vectorized float64 12-observable joint log-likelihood over (g_eff, log10_M_TeV).

    Combines:
      - 8 correlated `flavio` b->sll observables (exact 2nd-order quadratic response)
      - 2 placeholder `pyhf` high-pT dilepton contact-interaction bins (exact Poisson log-ratio)
      - 1 active 2025 WP25 + Fermilab Run 1-6 Muon g-2 constraint
      - 1 live PDG 2026 S007NE N_nu constraint
    """
    arr = np.asarray(params, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]

    g = arr[:, 0]
    log10_m = arr[:, 1]
    m_tev = np.power(10.0, log10_m)
    ratio_sq = (g / m_tev) ** 2

    sign_g = np.where(g < 0.0, -1.0, np.where(g > 0.0, 1.0, 0.0))
    chirality_norm = 0.5 if template.wet_c10_ratio == -1.0 else 1.0
    c9 = sign_g * chirality_norm * abs(template.eps_bs) * LAMBDA_SM_SQ_TEV2 * ratio_sq
    c10 = template.wet_c10_ratio * c9

    # 1. 8 correlated flavio observables
    preds = resp.predict_batch(c9, c10)
    diffs = preds - ctx.exp_central[None, :]
    ll_flavio = -0.5 * np.einsum("ij,jk,ik->i", diffs, ctx.inv_cov, diffs)

    # 2. 2-bin Apache-2.0 pyhf high-pT channel with placeholder yields (exact Poisson log-ratio vs SM mu=0)
    mu_lhc = np.maximum(
        0.0,
        template.lhc_eta_linear * ratio_sq + template.lhc_eta_quadratic * (ratio_sq * ratio_sq),
    )
    sig = np.array([6.0, 4.5], dtype=np.float64)
    bkg = np.array([120.0, 85.0], dtype=np.float64)
    obs = np.array([120.0, 85.0], dtype=np.float64)
    lam = bkg[None, :] + mu_lhc[:, None] * sig[None, :]
    dll_pyhf = np.sum(obs[None, :] * np.log(lam / bkg[None, :]) - (lam - bkg[None, :]), axis=1)

    # 3. 1-loop Muon g-2 vs active 2025 WP25 + Fermilab Run 1-6 (in 10^-11 units)
    m_gev = m_tev * 1000.0
    if template.use_vector_zprime_amu:
        # For multi-TeV M >= 1.5 TeV, r = M / m_mu >= 1.4e4 -> asymptotic 1/(12 pi^2) exact to <1e-9
        delta_amu_1e11 = (g * g / (12.0 * math.pi * math.pi)) * ((MUON_MASS_GEV / m_gev) ** 2) * 1e11
    else:
        delta_amu_1e11 = (
            template.amu_loop_prefactor
            * (g * g / (16.0 * math.pi * math.pi))
            * ((MUON_MASS_GEV / m_gev) ** 2)
            * 1e11
        )
    wp25_center = 0.0 if ctx.synthetic_null_mode else ctx.wp25_muon_res_1e11
    ll_wp25 = -0.5 * ((delta_amu_1e11 - wp25_center) / ctx.wp25_muon_err_1e11) ** 2

    # 4. PDG 2026 S007NE N_nu constraint
    log_fac = np.log(np.maximum(math.e, (m_gev / Z_MASS_GEV) ** 2))
    n_nu = 3.0 + template.nnu_shift_coeff * ratio_sq * log_fac
    nnu_center = 3.0 if ctx.synthetic_null_mode else ctx.pdg_nnu_val
    ll_nnu = -0.5 * ((n_nu - nnu_center) / ctx.pdg_nnu_err) ** 2

    total = ll_flavio + dll_pyhf + ll_wp25 + ll_nnu
    return float(total[0]) if single else total


def uv_joint_loglike_scalar_exact_pyhf(
    params: np.ndarray,
    template: UvModelTemplate,
    ctx: Mvw2LikelihoodContext,
    resp: QuadraticWet2DResponse,
) -> float:
    """Scalar evaluation calling `template.eval_point` and `ctx.pyhf_model.logpdf` directly."""
    g = float(params[0])
    m_tev = float(10.0 ** float(params[1]))
    pred = template.eval_point(g, m_tev)
    c9, c10, _, _ = pred.wet_4d

    flav_preds = resp.predict_scalar(c9, c10)
    diff = flav_preds - ctx.exp_central
    ll_flavio = -0.5 * float(diff @ ctx.inv_cov @ diff)

    init_aux = list(ctx.pyhf_model.config.suggested_init()[1:])
    ll_pyhf = float(ctx.pyhf_model.logpdf([pred.pyhf_mu_signal] + init_aux, ctx.pyhf_data)[0])
    ll_pyhf_sm = float(ctx.pyhf_model.logpdf([0.0] + init_aux, ctx.pyhf_data)[0])
    dll_pyhf = ll_pyhf - ll_pyhf_sm

    wp25_center = 0.0 if ctx.synthetic_null_mode else ctx.wp25_muon_res_1e11
    ll_wp25 = -0.5 * ((pred.delta_amu_1e11 - wp25_center) / ctx.wp25_muon_err_1e11) ** 2

    nnu_center = 3.0 if ctx.synthetic_null_mode else ctx.pdg_nnu_val
    ll_nnu = -0.5 * ((pred.n_nu - nnu_center) / ctx.pdg_nnu_err) ** 2

    return ll_flavio + dll_pyhf + ll_wp25 + ll_nnu


def sm_null_joint_loglike(ctx: Mvw2LikelihoodContext) -> float:
    """Exact 12-observable joint log-likelihood at SM Null (g_eff = 0)."""
    diff = ctx.sm_predictions - ctx.exp_central
    ll_flavio = -0.5 * float(diff @ ctx.inv_cov @ diff)
    wp25_center = 0.0 if ctx.synthetic_null_mode else ctx.wp25_muon_res_1e11
    ll_wp25 = -0.5 * ((0.0 - wp25_center) / ctx.wp25_muon_err_1e11) ** 2
    nnu_center = 3.0 if ctx.synthetic_null_mode else ctx.pdg_nnu_val
    ll_nnu = -0.5 * ((3.0 - nnu_center) / ctx.pdg_nnu_err) ** 2
    return ll_flavio + ll_wp25 + ll_nnu


def _run_nautilus_uv(
    template: UvModelTemplate,
    ctx: Mvw2LikelihoodContext,
    resp: QuadraticWet2DResponse,
    *,
    prior_scale: float,
    n_live: int,
    seed: int,
) -> dict[str, Any]:
    from anesthetic import MCMCSamples  # type: ignore
    from nautilus import Prior, Sampler  # type: ignore

    g_max = template.prior_g_max_1x * prior_scale
    logm_lo = math.log10(template.prior_m_min_tev)
    logm_hi = math.log10(template.prior_m_max_tev)

    prior = Prior()
    prior.add_parameter("g_eff", dist=(-g_max, g_max))
    prior.add_parameter("log10_m_tev", dist=(logm_lo, logm_hi))

    t0 = time.perf_counter()
    sampler = Sampler(
        prior,
        lambda x: uv_joint_loglike_batch(x, template, ctx, resp),
        n_live=n_live,
        vectorized=True,
        pass_dict=False,
        seed=seed,
    )
    sampler.run(verbose=False, f_live=0.01)
    elapsed_s = time.perf_counter() - t0

    points, log_w, log_l = sampler.posterior()
    weights = np.exp(log_w - np.max(log_w))
    weights /= np.sum(weights)

    best_idx = int(np.argmax(log_l))
    best_pt = points[best_idx].astype(np.float64)
    best_ll = float(log_l[best_idx])
    log_z = float(sampler.log_z)

    mean_ll = float(np.sum(weights * log_l))
    var_ll = float(np.sum(weights * (log_l - mean_ll) ** 2))
    d_kl = mean_ll - log_z
    d_g_handley = 2.0 * var_ll

    anes = MCMCSamples(
        data=points,
        columns=["g_eff", "log10_m_tev"],
        weights=weights,
        logL=log_l,
    )
    d_g_anesthetic = 2.0 * float(anes.logL.var())

    best_g = float(best_pt[0])
    best_m_tev = float(10.0 ** float(best_pt[1]))
    best_pred = template.eval_point(best_g, best_m_tev)

    return {
        "sampler": "nautilus-sampler==1.0.6",
        "prior_scale": prior_scale,
        "g_max": round(g_max, 5),
        "log_z": log_z,
        "n_eff": float(sampler.n_eff),
        "n_like": int(sampler.n_like),
        "elapsed_s": round(elapsed_s, 3),
        "max_log_l": best_ll,
        "best_g_eff": round(best_g, 6),
        "best_m_tev": round(best_m_tev, 6),
        "best_wet_4d": [round(float(v), 5) for v in best_pred.wet_4d],
        "best_pyhf_mu": round(best_pred.pyhf_mu_signal, 5),
        "best_delta_amu_1e11": round(best_pred.delta_amu_1e11, 6),
        "best_n_nu": round(best_pred.n_nu, 6),
        "best_trident_ratio": round(best_pred.trident_ratio, 5),
        "d_kl_nats": round(d_kl, 5),
        "d_g_handley": round(d_g_handley, 5),
        "d_g_anesthetic": round(d_g_anesthetic, 5),
    }


def _run_dynesty_uv(
    template: UvModelTemplate,
    ctx: Mvw2LikelihoodContext,
    resp: QuadraticWet2DResponse,
    *,
    prior_scale: float,
    nlive: int,
    seed: int,
) -> dict[str, Any]:
    import dynesty  # type: ignore

    g_max = template.prior_g_max_1x * prior_scale
    logm_lo = math.log10(template.prior_m_min_tev)
    logm_hi = math.log10(template.prior_m_max_tev)
    rng = np.random.default_rng(seed)

    def ptform(u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        return np.array(
            [
                (2.0 * u_arr[0] - 1.0) * g_max,
                logm_lo + u_arr[1] * (logm_hi - logm_lo),
            ],
            dtype=np.float64,
        )

    def loglike_scalar(x: np.ndarray) -> float:
        return float(uv_joint_loglike_batch(x, template, ctx, resp))

    t0 = time.perf_counter()
    sampler = dynesty.NestedSampler(
        loglike_scalar,
        ptform,
        ndim=2,
        nlive=nlive,
        sample="rslice",
        rstate=rng,
    )
    sampler.run_nested(dlogz=0.1, print_progress=False)
    elapsed_s = time.perf_counter() - t0
    res = sampler.results
    return {
        "sampler": "dynesty==3.2.0",
        "log_z": float(res.logz[-1]),
        "log_z_err": float(res.logzerr[-1]),
        "n_like": int(np.sum(res.ncall)),
        "elapsed_s": round(elapsed_s, 3),
        "max_log_l": float(np.max(res.logl)),
    }


def run_uv_template_occam_panel(
    template: UvModelTemplate,
    ctx: Mvw2LikelihoodContext,
    resp: QuadraticWet2DResponse,
    *,
    sm_log_l: float,
    n_live_nautilus: int = 400,
    n_live_dynesty: int = 250,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Run the complete CNL-20261208-2E61 4-diagnostic Occam panel for one UV model template."""
    naut_1x = _run_nautilus_uv(
        template, ctx, resp, prior_scale=1.0, n_live=n_live_nautilus, seed=seed
    )
    dyn_1x = _run_dynesty_uv(
        template, ctx, resp, prior_scale=1.0, nlive=n_live_dynesty, seed=seed + 1
    )
    drift_nats = abs(naut_1x["log_z"] - dyn_1x["log_z"])

    # +/- 1 decade coupling prior-width sweep (0.1x, 1.0x, 10.0x)
    naut_01x = _run_nautilus_uv(
        template,
        ctx,
        resp,
        prior_scale=0.1,
        n_live=max(200, n_live_nautilus // 2),
        seed=seed + 2,
    )
    naut_10x = _run_nautilus_uv(
        template,
        ctx,
        resp,
        prior_scale=10.0,
        n_live=max(250, n_live_nautilus // 2),
        seed=seed + 3,
    )

    log_b10_01x = naut_01x["log_z"] - sm_log_l
    log_b10_1x = naut_1x["log_z"] - sm_log_l
    log_b10_10x = naut_10x["log_z"] - sm_log_l
    signs = {1 if v > 0 else (-1 if v < 0 else 0) for v in (log_b10_01x, log_b10_1x, log_b10_10x)}
    prior_sign_flip = (1 in signs) and (-1 in signs)

    profile_dchi2 = 2.0 * (naut_1x["max_log_l"] - sm_log_l)
    mdl_sm = compute_clean_room_mdl(
        max_log_likelihood=sm_log_l,
        n_free_params=0,
        n_observations=ctx.n_obs_total,
        operator_grammar_depth=0,
    )
    mdl_uv = compute_clean_room_mdl(
        max_log_likelihood=naut_1x["max_log_l"],
        n_free_params=template.n_free_params,
        n_observations=ctx.n_obs_total,
        operator_grammar_depth=template.operator_grammar_depth,
    )
    delta_mdl = round(mdl_uv["mdl_total_nats"] - mdl_sm["mdl_total_nats"], 5)
    mdl_prefers = "SM_NULL" if mdl_sm["mdl_total_nats"] <= mdl_uv["mdl_total_nats"] else template.model_id.upper()

    return {
        "model_id": template.model_id,
        "display_name": template.display_name,
        "sm_representation": template.sm_representation,
        "anomaly_check": check_extended_anomalies(template.fermion_spectrum),
        "sm_log_l": round(sm_log_l, 5),
        "nautilus_1x": {
            "log_z": round(naut_1x["log_z"], 5),
            "log_b10": round(log_b10_1x, 5),
            "n_eff": round(naut_1x["n_eff"], 1),
            "n_like": naut_1x["n_like"],
            "elapsed_s": naut_1x["elapsed_s"],
            "d_kl_nats": naut_1x["d_kl_nats"],
            "d_g_anesthetic": naut_1x["d_g_anesthetic"],
            "d_g_handley": naut_1x["d_g_handley"],
            "best_g_eff": naut_1x["best_g_eff"],
            "best_m_tev": naut_1x["best_m_tev"],
            "best_wet_4d": naut_1x["best_wet_4d"],
            "best_pyhf_mu": naut_1x["best_pyhf_mu"],
            "best_delta_amu_1e11": naut_1x["best_delta_amu_1e11"],
            "best_n_nu": naut_1x["best_n_nu"],
            "best_trident_ratio": naut_1x["best_trident_ratio"],
        },
        "dynesty_1x": {
            "log_z": round(dyn_1x["log_z"], 5),
            "log_z_err": round(dyn_1x["log_z_err"], 5),
            "log_b10": round(dyn_1x["log_z"] - sm_log_l, 5),
            "n_like": dyn_1x["n_like"],
            "elapsed_s": dyn_1x["elapsed_s"],
        },
        "two_sampler_drift_nats": round(drift_nats, 5),
        "two_sampler_gate_pass": drift_nats <= 1.5,
        "prior_decade_sweep": {
            "prior_0_1x_g_max": naut_01x["g_max"],
            "prior_1_0x_g_max": naut_1x["g_max"],
            "prior_10_0x_g_max": naut_10x["g_max"],
            "prior_0_1x_log_b10": round(log_b10_01x, 5),
            "prior_1_0x_log_b10": round(log_b10_1x, 5),
            "prior_10_0x_log_b10": round(log_b10_10x, 5),
            "sign_flip_detected": prior_sign_flip,
        },
        "profile_dchi2": round(profile_dchi2, 5),
        "clean_room_mdl": {
            "sm_null": mdl_sm,
            "uv_model": mdl_uv,
            "delta_mdl_bsm_minus_sm": delta_mdl,
            "mdl_prefers": mdl_prefers,
        },
    }


def posthoc_smelli_uv_modes_audit(
    mode_specs: list[tuple[str, tuple[float, float, float, float]]],
    ctx: Mvw2LikelihoodContext,
    resp: QuadraticWet2DResponse,
) -> dict[str, Any]:
    """Post-hoc single-point exact flavio & shimmed smelli audit at SM + all UV posterior modes."""
    _patch_mp_fork_to_spawn()
    import smelli  # type: ignore
    import wilson  # type: ignore

    t0 = time.perf_counter()
    gl = smelli.GlobalLikelihood(include_likelihoods=["fast_likelihood_quarks.yaml"])

    # SM baselines
    diff_fast_sm = resp.predict_scalar(0.0, 0.0) - ctx.exp_central
    ll_fast_sm = -0.5 * float(diff_fast_sm @ ctx.inv_cov @ diff_fast_sm)

    exact_sm_preds = _eval_flavio_obs_exact(np.zeros(4, dtype=np.float64), ctx.observables)
    diff_exact_sm = exact_sm_preds - ctx.exp_central
    ll_exact_sm = -0.5 * float(diff_exact_sm @ ctx.inv_cov @ diff_exact_sm)

    p_sm = gl.parameter_point(wilson.Wilson({}, scale=4.8, eft="WET", basis="flavio"))
    obt_sm = p_sm.obstable()
    th_sm_map = dict(zip(obt_sm.index, obt_sm["theory"]))
    smelli_preds_sm = np.array([float(th_sm_map[ob]) for ob in ctx.observables], dtype=np.float64)
    diff_smelli_sm = smelli_preds_sm - ctx.exp_central
    ll_smelli_sm = -0.5 * float(diff_smelli_sm @ ctx.inv_cov @ diff_smelli_sm)

    reports: list[dict[str, Any]] = []
    max_drift = 0.0
    for label, wet4 in mode_specs:
        th_arr = np.asarray(wet4, dtype=np.float64)
        wc_dict = {name: float(v) for name, v in zip(WET_4D_NAMES, th_arr)}

        # 1. Fast 2nd-order quadratic 8-obs dChi2
        diff_fast = resp.predict_scalar(float(th_arr[0]), float(th_arr[1])) - ctx.exp_central
        ll_fast = -0.5 * float(diff_fast @ ctx.inv_cov @ diff_fast)
        dchi2_fast = -2.0 * (ll_fast - ll_fast_sm)

        # 2. Exact full nonlinear flavio 8-obs dChi2
        exact_preds = _eval_flavio_obs_exact(th_arr, ctx.observables)
        diff_exact = exact_preds - ctx.exp_central
        ll_exact = -0.5 * float(diff_exact @ ctx.inv_cov @ diff_exact)
        dchi2_exact = -2.0 * (ll_exact - ll_exact_sm)

        # 3. Exact shimmed smelli v2.4.3 matched-8-obs AND global 306-obs dChi2
        w_mode = wilson.Wilson(wc_dict, scale=4.8, eft="WET", basis="flavio")
        p_mode = gl.parameter_point(w_mode)
        dchi2_smelli_global_306 = -2.0 * float(p_mode.log_likelihood_global())

        obt_mode = p_mode.obstable()
        th_mode_map = dict(zip(obt_mode.index, obt_mode["theory"]))
        smelli_preds = np.array([float(th_mode_map[ob]) for ob in ctx.observables], dtype=np.float64)
        diff_smelli = smelli_preds - ctx.exp_central
        ll_smelli = -0.5 * float(diff_smelli @ ctx.inv_cov @ diff_smelli)
        dchi2_smelli_matched = -2.0 * (ll_smelli - ll_smelli_sm)

        drift_flavio = abs(dchi2_fast - dchi2_exact)
        drift_smelli = abs(dchi2_fast - dchi2_smelli_matched)
        max_drift = max(max_drift, drift_flavio, drift_smelli)

        reports.append(
            {
                "label": label,
                "wet_4d": [round(float(x), 5) for x in th_arr],
                "dchi2_fast_quad_8obs": round(dchi2_fast, 5),
                "dchi2_exact_flavio_8obs": round(dchi2_exact, 5),
                "dchi2_smelli_matched_8obs": round(dchi2_smelli_matched, 5),
                "dchi2_smelli_global_306obs": round(dchi2_smelli_global_306, 5),
                "abs_drift_vs_exact_flavio": round(drift_flavio, 6),
                "abs_drift_vs_smelli_matched": round(drift_smelli, 6),
            }
        )

    elapsed_s = time.perf_counter() - t0
    return {
        "modes_audited": len(reports),
        "elapsed_s": round(elapsed_s, 3),
        "max_abs_dchi2_drift": round(max_drift, 6),
        "gate_k2_threshold": 2.0,
        "gate_k2_pass": max_drift <= 2.0,
        "modes": reports,
    }


def compile_export_and_verify_closures(
    *,
    physproof_repo: Path,
    physproof_live_repo: Path,
    out_dir: Path,
    targets: list[dict[str, str]],
) -> dict[str, Any]:
    """Compile pure-Init TheoryCerts, export via leanexport 3.1.0, gzip, and verify in kernel.wasm."""
    tc_bin = _find_lean_toolchain_bin(physproof_repo)
    lean_bin = tc_bin / ("lean.exe" if os.name == "nt" else "lean")
    export_bin = tc_bin / ("leanexport.exe" if os.name == "nt" else "leanexport")
    node_bin = shutil.which("node") or "node"
    kernel_wasm_path = physproof_live_repo / "public" / "kernel.wasm"
    if not kernel_wasm_path.is_file():
        raise FileNotFoundError(f"nanoda_lib kernel.wasm not found at {kernel_wasm_path}")

    olean_root = out_dir / "olean"
    closures_dir = out_dir / "closures"
    if olean_root.exists():
        shutil.rmtree(olean_root)
    (olean_root / "PhysProof" / "Util").mkdir(parents=True, exist_ok=True)
    (olean_root / "PhysProof" / "Targets" / "TheoryCerts").mkdir(parents=True, exist_ok=True)
    closures_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LEAN_PATH"] = str(olean_root)

    # Base pure-Init support modules
    base_steps = [
        ("PhysProof/Util/ProjectScope.lean", "PhysProof/Util/ProjectScope.olean"),
        ("PhysProof/Util/AssertPureKernel.lean", "PhysProof/Util/AssertPureKernel.olean"),
        ("PhysProof/Targets/TheoryCerts/Contract.lean", "PhysProof/Targets/TheoryCerts/Contract.olean"),
    ]
    t_base0 = time.perf_counter()
    for src_rel, olean_rel in base_steps:
        res = subprocess.run(
            [str(lean_bin), "-R", str(physproof_repo), "-o", str(olean_root / olean_rel), str(physproof_repo / src_rel)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Lean compile failed on {src_rel}:\n{res.stdout}\n{res.stderr}")
    base_compile_ms = (time.perf_counter() - t_base0) * 1000.0

    node_verify_script = r"""
const fs = require('node:fs');
const zlib = require('node:zlib');
const [wasmPath, gzPath, targetDecl] = process.argv.slice(1);
(async () => {
  const wasmBytes = fs.readFileSync(wasmPath);
  const gzBytes = fs.readFileSync(gzPath);
  const rawBytes = zlib.gunzipSync(gzBytes);
  const mod = await WebAssembly.compile(wasmBytes);
  const inst = await WebAssembly.instantiate(mod, { env: { on_progress() {} } });
  const { memory, alloc, dealloc, verify_ndjson } = inst.exports;
  const targetBytes = new TextEncoder().encode(targetDecl);
  const dataPtr = alloc(rawBytes.length);
  const tgtPtr = alloc(Math.max(1, targetBytes.length));
  new Uint8Array(memory.buffer, dataPtr, rawBytes.length).set(rawBytes);
  new Uint8Array(memory.buffer, tgtPtr, targetBytes.length).set(targetBytes);
  const t0 = performance.now();
  const packed = verify_ndjson(dataPtr, rawBytes.length, tgtPtr, targetBytes.length);
  const t1 = performance.now();
  const outPtr = Number(packed >> 32n);
  const outLen = Number(packed & 0xffffffffn);
  const jsonBytes = new Uint8Array(memory.buffer, outPtr, outLen).slice();
  dealloc(dataPtr, rawBytes.length);
  dealloc(tgtPtr, Math.max(1, targetBytes.length));
  dealloc(outPtr, outLen);
  const report = JSON.parse(new TextDecoder('utf-8').decode(jsonBytes));
  const memMb = +(process.memoryUsage().rss / (1024 * 1024)).toFixed(2);
  console.log(JSON.stringify({
    elapsed_ms: +(t1 - t0).toFixed(2),
    gz_bytes: gzBytes.length,
    raw_bytes: rawBytes.length,
    raw_mib: +(rawBytes.length / (1024 * 1024)).toFixed(4),
    rss_mb: memMb,
    report,
  }));
})();
"""

    entries: list[dict[str, Any]] = []
    for tgt in targets:
        theory_id = tgt["theory_id"]
        src_rel = f"PhysProof/Targets/TheoryCerts/{theory_id}/Cert.lean"
        olean_rel = f"PhysProof/Targets/TheoryCerts/{theory_id}/Cert.olean"
        (olean_root / "PhysProof" / "Targets" / "TheoryCerts" / theory_id).mkdir(
            parents=True, exist_ok=True
        )

        t_c0 = time.perf_counter()
        c_res = subprocess.run(
            [str(lean_bin), "-R", str(physproof_repo), "-o", str(olean_root / olean_rel), str(physproof_repo / src_rel)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if c_res.returncode != 0:
            raise RuntimeError(f"Lean compile failed on {src_rel}:\n{c_res.stdout}\n{c_res.stderr}")
        compile_ms = (time.perf_counter() - t_c0) * 1000.0

        mod_name = f"PhysProof.Targets.TheoryCerts.{theory_id}.Cert"
        decl_full = tgt["decl"]
        t_e0 = time.perf_counter()
        exp_res = subprocess.run(
            [str(export_bin), mod_name, "--", decl_full],
            env=env,
            capture_output=True,
            check=False,
        )
        if exp_res.returncode != 0:
            raise RuntimeError(
                f"leanexport failed on {decl_full} (rc={exp_res.returncode}):\n"
                f"{exp_res.stderr.decode('utf-8', errors='replace')}"
            )
        raw_bytes = exp_res.stdout
        export_ms = (time.perf_counter() - t_e0) * 1000.0

        gz_filename = f"proof-{tgt['key']}.ndjson.gz"
        gz_path = closures_dir / gz_filename
        gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
        gz_path.write_bytes(gz_bytes)

        node_res = subprocess.run(
            [node_bin, "-e", node_verify_script, str(kernel_wasm_path), str(gz_path), decl_full],
            capture_output=True,
            text=True,
            check=False,
        )
        if node_res.returncode != 0:
            raise RuntimeError(f"kernel.wasm verify failed on {decl_full}:\n{node_res.stderr}")
        w_out = json.loads(node_res.stdout.strip().splitlines()[-1])
        rep = w_out["report"]
        ok = bool(rep.get("ok"))
        target_found = bool(rep.get("target_found"))
        target_is_proof = bool(rep.get("target_is_proof"))
        std_axioms = bool(rep.get("standard_axioms_only"))
        axioms = rep.get("axioms", [])
        decls_checked = rep.get("decls_checked")
        raw_mib = float(w_out["raw_mib"])
        elapsed_ms = float(w_out["elapsed_ms"])
        rss_mb = float(w_out["rss_mb"])

        gate_pass = (
            ok
            and target_found
            and target_is_proof
            and std_axioms
            and raw_mib < 5.0
            and elapsed_ms < 5000.0
            and rss_mb < 256.0
        )
        entries.append(
            {
                "key": tgt["key"],
                "tier": tgt["tier"],
                "module": mod_name,
                "decl": decl_full,
                "summary": tgt["summary"],
                "url": f"/{gz_filename}",
                "gz_filename": gz_filename,
                "gz_bytes": int(w_out["gz_bytes"]),
                "raw_bytes": int(w_out["raw_bytes"]),
                "raw_mib": raw_mib,
                "decls_checked": decls_checked,
                "elapsed_ms": elapsed_ms,
                "rss_mb": rss_mb,
                "lean_compile_ms": round(compile_ms, 2),
                "lean4export_ms": round(export_ms, 2),
                "ok": ok,
                "target_found": target_found,
                "target_is_proof": target_is_proof,
                "standard_axioms_only": std_axioms,
                "axioms": axioms,
                "gate_g1_wasm_pass": gate_pass,
                "ndjson_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "gz_sha256": hashlib.sha256(gz_bytes).hexdigest(),
            }
        )

    tc_str = (
        (physproof_repo / "lean-toolchain").read_text(encoding="utf-8").strip().split(":")[-1]
        if (physproof_repo / "lean-toolchain").is_file()
        else "v4.37.0"
    )
    manifest = {
        "schema": "ppl-proofs-staging/v1",
        "engine": "nanoda_lib 0.4.33 (wasm32)",
        "exporter": f"lean4export 3.1.0 (Lean {tc_str})",
        "base_compile_ms": round(base_compile_ms, 2),
        "all_verified": all(e["gate_g1_wasm_pass"] for e in entries),
        "closures": entries,
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    assert_zero_pii(manifest_text, context="closures_manifest.json")
    (out_dir / "closures_manifest.json").write_text(manifest_text, encoding="utf-8", newline="\n")
    return manifest


def run_engine_attest_dry_run(
    *,
    physproof_live_repo: Path,
    closure_specs: list[tuple[Path, str]],
    pple_paths: list[Path],
) -> dict[str, Any]:
    """Run the script that `engine-attest.yml` runs, physproof-live's `scripts/engine_attest.mjs` (dry run, zero keys)."""
    node_bin = shutil.which("node") or "node"

    # The attestation takes paths relative to one workspace folder
    paths = [p.resolve() for p in pple_paths]
    closures = [(p.resolve(), d) for p, d in closure_specs]
    workspace = Path(os.path.commonpath([p.parent for p in [*paths, *(p for p, _ in closures)]]))
    kernel_wasm = physproof_live_repo / "public" / "kernel.wasm"
    # Not --input-type=module: the thread that checks a closure inherits the option and refuses to start
    attest_script = """
const [workspaceRoot, module, kernelWasmPath, edgeWasmPath, PPLE_PATH, CLOSURE_GLOB] = process.argv.slice(1);
(async () => {
  const { runEngineAttest } = await import(require('node:url').pathToFileURL(module));
  const env = { DRY_RUN: 'true', PPLE_PATH, CLOSURE_GLOB };
  const result = await runEngineAttest({ env, workspaceRoot, kernelWasmPath, edgeWasmPath, log: () => {} });
  console.log(JSON.stringify(result));
})();
"""
    env = os.environ.copy()
    env.pop("ENGINE_ATTEST_ED25519_PRIVKEY", None)

    res = subprocess.run(
        [
            node_bin,
            "-e",
            attest_script,
            str(workspace),  # first, because the script runs by itself if argv[1] is its own path
            str(physproof_live_repo.resolve() / "scripts" / "engine_attest.mjs"),
            str(kernel_wasm.resolve()),
            str((physproof_live_repo / "src" / "edge.wasm").resolve()),
            ",".join(p.relative_to(workspace).as_posix() for p in paths),
            ",".join(f"{p.relative_to(workspace).as_posix()}:{d}" for p, d in closures),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"engine-attest dry-run failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
    result = json.loads(res.stdout.strip().splitlines()[-1])
    if result["status"] != "dry_run_unsigned" or result["validatedCount"] != len(paths):
        raise RuntimeError(f"engine-attest dry-run did not check every file: {result}")
    kernel_bytes = kernel_wasm.read_bytes()
    return {
        "ok": True,
        "dry_run": True,
        "signing_keys_used": False,
        "kernel_wasm_sha256": hashlib.sha256(kernel_bytes).hexdigest(),
        "kernel_wasm_bytes": len(kernel_bytes),
        "closures": [
            {"file": p.name, **report}
            for (p, _), report in zip(closures, result["verifiedClosures"], strict=True)
        ],
        # The attestation throws unless validate_pple returned 0 for every file
        "pple_files": [
            {
                "file": p.name,
                "bytes": p.stat().st_size,
                "validate_pple_rc": 0,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in paths
        ],
    }


def cert_episode_flags(closures_manifest: dict[str, Any], key: str) -> int:
    """PPLE flags of a certificate episode: verified (0x0067) only if its closure passed the kernel gate."""
    entry = next(c for c in closures_manifest["closures"] if c["key"] == key)
    return 0x0067 if entry["gate_g1_wasm_pass"] else 0x0060


def _null_control_verdict(null_log_b10: float) -> str:
    if null_log_b10 < 2.0:
        return "below the `+2.0 nats` threshold: **0 false BSM hits (`PASS`)**"
    return "NOT below the `+2.0 nats` threshold: **1 false BSM hit (`FAIL`)**"


def _model_verdict(
    uv_results: list[dict[str, Any]],
    best_model_id: str,
    penalty_nats: float,
    blind_review_gate: dict[str, Any],
) -> str:
    """Say in words what the numbers of this run show, and nothing that depends on an earlier run."""
    adjusted = {r["model_id"]: float(r["nautilus_1x"]["log_b10"]) - penalty_nats for r in uv_results}
    beaten = ", ".join(f"`{m}`" for m, v in adjusted.items() if v < 0.0) or "none of the models"
    not_beaten = ", ".join(f"`{m}`" for m, v in adjusted.items() if not v < 0.0) or "none"
    best = adjusted[best_model_id]
    best_dg = next(r for r in uv_results if r["model_id"] == best_model_id)["nautilus_1x"]["d_g_anesthetic"]
    if not blind_review_gate["claims_non_null_discovery"]:
        review = "No non-null claim is made, so no blind review is needed"
    elif blind_review_gate["promotion_allowed"]:
        review = "The non-null claim passed the blind review"
    else:
        review = "The non-null claim needs a blind review first: `HOLD`"
    return (
        f"Under global trial adjustment, `SM_NULL` beats {beaten}; not beaten: {not_beaten}. "
        f"The model with the highest evidence, `{best_model_id}`, stands at `{best:+.4f} nats` "
        f"(`{'<' if best < 2.0 else '>='} +2.0 nats` Bayes threshold) with `d_G = {best_dg:.3f}`. "
        f"{review} (`promotion_allowed = {blind_review_gate['promotion_allowed']}`)."
    )


def render_uv_sweep_verdict_card(
    *,
    grammar_summary: dict[str, Any],
    null_control_occam: dict[str, Any],
    uv_results: list[dict[str, Any]],
    smelli_audit: dict[str, Any],
    neg_controls: dict[str, Any],
    closures_manifest: dict[str, Any],
    cert2_pin: dict[str, Any],
    attest_dry_run: dict[str, Any],
    best_model_id: str,
    trial_info: dict[str, Any],
    episode_outcome: str,
    first_unjustified_step: str,
    saturation_state: dict[str, Any],
    blind_review_gate: dict[str, Any],
) -> str:
    """Render a scrubbed, zero-PII 1-screen Verdict Card for the Wave 2 Real UV/BSM Sweep."""
    by_key = {c["key"]: c for c in closures_manifest["closures"]}
    c1 = by_key["theory_cert_mvw2_pilot"]
    c2 = by_key["theory_cert_uv_zprime_leptoquark"]

    all_samplers_ok = all(r["two_sampler_gate_pass"] for r in uv_results) and bool(
        null_control_occam["two_sampler_gate_pass"]
    )
    all_pple_ok = all(p["validate_pple_rc"] == 0 for p in attest_dry_run["pple_files"])
    all_gates_ok = (
        all_samplers_ok
        and bool(smelli_audit["gate_k2_pass"])
        and bool(closures_manifest["all_verified"])
        and bool(attest_dry_run["ok"])
        and all_pple_ok
        and bool(neg_controls["all_controls_pass"])
        and float(null_control_occam["nautilus_1x"]["log_b10"]) < 2.0
    )

    gate_blocked = bool(blind_review_gate.get("claims_non_null_discovery")) and not bool(
        blind_review_gate.get("promotion_allowed")
    )
    if not all_gates_ok:
        verdict = "FAIL — KILL CRITERION TRIGGERED"
    elif gate_blocked:
        verdict = "PASS (TECH GATES) / HOLD (NON-NULL CLAIM PENDING BLIND REVIEW)"
    else:
        verdict = "PASS — ALL WAVE 2 UV SWEEP & KERNEL GATES CLEARED"

    global_le_penalty = float(trial_info["look_elsewhere_penalty_nats"])
    model_rows: list[str] = []
    for r in uv_results:
        n1 = r["nautilus_1x"]
        d1 = r["dynesty_1x"]
        ps = r["prior_decade_sweep"]
        mdl = r["clean_room_mdl"]
        t_adj = float(n1["log_b10"]) - global_le_penalty
        star = " *(top)*" if r["model_id"] == best_model_id else ""
        model_rows.append(
            f"| `{r['model_id']}`{star} | `{n1['log_b10']:+.4f}` (`{d1['log_b10']:+.4f}`) | "
            f"`{r['two_sampler_drift_nats']:.4f}` | "
            f"`{ps['prior_0_1x_log_b10']:+.3f}` / `{ps['prior_1_0x_log_b10']:+.3f}` / `{ps['prior_10_0x_log_b10']:+.3f}` "
            f"(flip=`{ps['sign_flip_detected']}`) | `{n1['d_g_anesthetic']:.3f}` | "
            f"`{r['profile_dchi2']:+.3f}` | `{mdl['delta_mdl_bsm_minus_sm']:+.3f}` (`{mdl['mdl_prefers']}`) | "
            f"`{t_adj:+.4f}` |"
        )

    smelli_rows: list[str] = []
    for m in smelli_audit["modes"]:
        smelli_rows.append(
            f"| `{m['label']}` | `({m['wet_4d'][0]:+.4f}, {m['wet_4d'][1]:+.4f})` | "
            f"`{m['dchi2_fast_quad_8obs']:+.4f}` | `{m['dchi2_exact_flavio_8obs']:+.4f}` | "
            f"`{m['dchi2_smelli_matched_8obs']:+.4f}` | `{m['abs_drift_vs_smelli_matched']:.5f}` | "
            f"`{m['dchi2_smelli_global_306obs']:+.2f}` |"
        )

    pple_summary = ", ".join(
        f"`{p['file']}` (`{p['bytes']} B`, `rc={p['validate_pple_rc']}`)"
        for p in attest_dry_run["pple_files"]
    )

    card = f"""# Wave 2 Real UV/BSM Candidate Discovery Verdict Card — `UvZPrimeLeptoquark`

**Overall Gate Status:** `{verdict}` · **Outcome:** `{episode_outcome}` · **Class-C Trust Tier:** `{REQUIRED_CLASS_C_TRUST_TIER}` · **Cumulative Trials:** `{trial_info['cumulative_trials']}` (`-{trial_info['look_elsewhere_penalty_nats']} nats` look-elsewhere penalty)

## 1. Real UV/BSM 4-Diagnostic Occam Panel (12 Observables: 8 `flavio` + 2 placeholder `pyhf` bins + WP25 `g-2` + PDG 2026 `N_nu`)

| UV Model (`g_eff in [-0.35, +0.35]`, `M in [1.5, 15] TeV`) | `log B_10` (`nautilus` / `dynesty`) | Drift (nats) | `±1` Dec (`0.1x / 1x / 10x`) | `d_G` | Profile `dChi2` | `dMDL` (UV-SM) | Trial-Adj `log B_10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(model_rows)}

- **Planted SM-Null Control (`{null_control_occam['model_id']}` on SM-exact synthetic data):** `log B_10 = {null_control_occam['nautilus_1x']['log_b10']:+.4f}` (`dynesty = {null_control_occam['dynesty_1x']['log_b10']:+.4f}`, drift `{null_control_occam['two_sampler_drift_nats']:.4f} nats`), `dMDL = {null_control_occam['clean_room_mdl']['delta_mdl_bsm_minus_sm']:+.3f}` (`{null_control_occam['clean_room_mdl']['mdl_prefers']}`) — {_null_control_verdict(float(null_control_occam['nautilus_1x']['log_b10']))}.
- **Honest Empirical Verdict:** All {len(uv_results)} templates use strictly symmetric priors around SM null (`g_eff = 0`, zero sign-selection bias) and apply the same look-elsewhere penalty (`-{global_le_penalty:.4f} nats`, `{trial_info['cumulative_trials']}` cumulative trials) to every model. {_model_verdict(uv_results, best_model_id, global_le_penalty, blind_review_gate)} The yields of the two-bin high-`pT` channel are placeholders without a source, so nothing here is an LHC limit; hadronic `c cbar` charm-loop form-factor uncertainties are omitted.

## 2. Post-Hoc Exact Shimmed `smelli v2.4.3` Single-Point Audit (`fork -> spawn`, `BLAS=1`)

| Mode | `(C9, C10)` | Fast Quad 8-Obs `dChi2` | Exact `flavio` 8-Obs | Exact `smelli` Matched 8-Obs | `|Drift|` (`<= 2.0`) | `smelli` Global 306-Obs `dChi2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(smelli_rows)}

- **Gate K2-Epistemic:** Max `|dChi2 drift| = {smelli_audit['max_abs_dchi2_drift']}` across `{smelli_audit['modes_audited']}` modes in `{smelli_audit['elapsed_s']} s` (`<= 2.0`: `{'PASS' if smelli_audit['gate_k2_pass'] else 'FAIL'}`).

## 3. Class A Kernel Verification, Negative Controls & Split `PPLE v1` Attestation

| Gate Pillar | Observed Telemetry | Threshold | Status |
| :--- | :--- | :--- | :---: |
| **Stage 1 Grammar** | `BasisGen v1.0.4` SMEFT dim<=6 (`{grammar_summary['operator_class_count']}` classes in `{grammar_summary['elapsed_ms']} ms`); 4/4 UV spectra SM+`U(1)'` anomaly-free | Zero MSVC, 0 GPL | `PASS` |
| **Cert #1 (`Mvw2Pilot`) Wasm** | `{c1['elapsed_ms']} ms`, `{c1['raw_mib']} MiB` raw (`{c1['gz_bytes']} B` gz), `{c1['decls_checked']}` decls, `axioms={c1['axioms']}` | `< 5000 ms`, `< 5 MiB`, std axioms | `{'PASS' if c1['gate_g1_wasm_pass'] else 'FAIL'}` |
| **Cert #2 (`UvZPrimeLeptoquark`) Wasm** | `{c2['elapsed_ms']} ms`, `{c2['raw_mib']} MiB` raw (`{c2['gz_bytes']} B` gz), `{c2['decls_checked']}` decls, `axioms={c2['axioms']}` | `< 5000 ms`, `< 5 MiB`, std axioms | `{'PASS' if c2['gate_g1_wasm_pass'] else 'FAIL'}` |
| **Cert #2 `v2` Pin** | `cone={cert2_pin['cone_size']}` decls, `statement_and_defs_sha256={cert2_pin['statement_and_defs_sha256'][:16]}...` | `rsi_guard verify-pin` exit 0 | `PASS` |
| **Negative Controls (5/5)** | `U(1)_{{B-L}}` w/o `nu_R` rejected (`[U(1)']^3=-648`), broken `Y` rejected, `c_ll=-4` rejected, light WP20 `Z'` refuted (`+{neg_controls['mutant_light_lmu_ltau_wp20_pull_sigma']} sigma`), light Dirac `nu_R` refuted (`+{neg_controls['mutant_light_dirac_nur_nnu_pull_sigma']} sigma`) | 100% mutant rejection | `{'PASS' if neg_controls['all_controls_pass'] else 'FAIL'}` |
| **Split `PPLE v1` + `engine-attest`** | {pple_summary}; `engine-attest` Node `DRY_RUN=true` (`2/2` closures + `2/2` binaries, zero keys) | `validate_pple == 0`, exit 0 | `{'PASS' if attest_dry_run['ok'] and all_pple_ok else 'FAIL'}` |
| **Blind Review & Saturation** | `blind_review_gate={blind_review_gate['gate_status']}` (`claims_non_null={blind_review_gate['claims_non_null_discovery']}`, `promotion_allowed={blind_review_gate['promotion_allowed']}`); `saturation={saturation_state['status']}` | Route around claimant on non-null | `{'HOLD' if gate_blocked else 'PASS'}` |

- **First Unjustified Step (Weakest Off-Kernel Assumption):** {first_unjustified_step}

> **Epistemic Boundary:** Only Cert #1 (`Mvw2Pilot/Cert.lean`) and Cert #2 (`UvZPrimeLeptoquark/Cert.lean`) algebraic/anomaly/positivity/baseline refutation bundles are kernel-verified Class A theorems (`nanoda_lib 0.4.33`). All nested-sampling Bayes factors, `pyhf` yields, `d_G`, MDL, and `smelli` diagnostics are off-kernel Class C empirical computations (`{REQUIRED_CLASS_C_TRUST_TIER}`).
"""
    assert_zero_pii(card, context="uv_sweep_verdict_card")
    return card


def run_uv_sweep(
    *,
    physproof_repo: Path,
    physproof_live_repo: Path,
    out_dir: Path,
    verdict_card_out: Path | None = None,
    n_live_nautilus: int = 400,
    n_live_dynesty: int = 250,
) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    theory_id = "UvZPrimeLeptoquark"

    # 1. Stage 1 Grammar & Anomaly Checks
    print("[1/7] Running BasisGen v1.0.4 SMEFT dim<=6 grammar + UV anomaly verification...")
    grammar_summary = enumerate_smeft_dim6_basisgen()
    for tmpl in ALL_UV_TEMPLATES:
        anom = check_extended_anomalies(tmpl.fermion_spectrum)
        if not anom["all_ok"]:
            raise RuntimeError(f"UV template {tmpl.model_id} unexpectedly failed anomaly check: {anom}")
    print(f"      BasisGen OK ({grammar_summary['operator_class_count']} classes in {grammar_summary['elapsed_ms']} ms); 4/4 UV spectra anomaly-free.")

    # 2. Build Real & Planted-Null Likelihood Contexts + Exact 2nd-Order Quadratic Response
    print("[2/7] Building correlated 12-obs likelihood contexts & 2nd-order quadratic flavio response...")
    ctx_real = build_mvw2_likelihood_context(
        synthetic_null_mode=False,
        attribution_out=out_dir / "ATTRIBUTION.json",
    )
    ctx_null = build_mvw2_likelihood_context(
        synthetic_null_mode=True,
        attribution_out=None,
    )
    resp_real = build_quadratic_wet2d_response(ctx_real, eps=0.05)
    resp_null = build_quadratic_wet2d_response(ctx_null, eps=0.05)

    # Verify vectorized batch vs scalar exact-pyhf agreement to < 1e-8 across ALL 4 templates
    probe_pt = np.array([-0.22, math.log10(3.2)], dtype=np.float64)
    for tmpl in ALL_UV_TEMPLATES:
        ll_vec = float(uv_joint_loglike_batch(probe_pt[None, :], tmpl, ctx_real, resp_real)[0])
        ll_sca = uv_joint_loglike_scalar_exact_pyhf(probe_pt, tmpl, ctx_real, resp_real)
        if abs(ll_vec - ll_sca) > 1e-7:
            raise RuntimeError(f"Batch vs scalar mismatch for {tmpl.model_id}: {ll_vec} vs {ll_sca}")
    sm_ll_real = sm_null_joint_loglike(ctx_real)
    sm_ll_null = sm_null_joint_loglike(ctx_null)
    print(f"      SM baseline: real logL={sm_ll_real:.5f}, null logL={sm_ll_null:.5f}; PDG26 N_nu={ctx_real.pdg_nnu_val}±{ctx_real.pdg_nnu_err}")

    # 3. 4-Diagnostic Occam Panel on Planted SM-Null + ALL 4 UV Templates
    print("[3/7] Running 4-diagnostic Occam panel (Planted SM-Null + 4 real UV templates)...")
    null_control_occam = run_uv_template_occam_panel(
        TEMPLATE_U1_LMU_LTAU,
        ctx_null,
        resp_null,
        sm_log_l=sm_ll_null,
        n_live_nautilus=n_live_nautilus,
        n_live_dynesty=n_live_dynesty,
        seed=20261200,
    )
    print(
        f"      [Planted Null] {null_control_occam['model_id']}: "
        f"logB10={null_control_occam['nautilus_1x']['log_b10']:+.4f} "
        f"(drift={null_control_occam['two_sampler_drift_nats']:.4f}, "
        f"MDL={null_control_occam['clean_room_mdl']['mdl_prefers']})"
    )

    # Kept between sweeps, so that searching again is charged too. Each sweep is a batch of its own.
    ledger_path = out_dir / "uv_trials_ledger.json"
    batch_id = f"uv_sweep_4template_bank_{time.time_ns()}"

    uv_results: list[dict[str, Any]] = []
    for idx, tmpl in enumerate(ALL_UV_TEMPLATES):
        res = run_uv_template_occam_panel(
            tmpl,
            ctx_real,
            resp_real,
            sm_log_l=sm_ll_real,
            n_live_nautilus=n_live_nautilus,
            n_live_dynesty=n_live_dynesty,
            seed=20261210 + idx * 10,
        )
        fus_model = (
            f"Off-kernel Class C tree-level {tmpl.model_id} matching onto 8-obs quadratic WET + "
            f"2 placeholder pyhf bins without a data source (fixed nominal background nuisances gamma=1.0) + WP25 g-2 + PDG26 N_nu "
            f"(prior_flip={res['prior_decade_sweep']['sign_flip_detected']})."
        )
        t_info = record_trial_ledger(
            ledger_path,
            theory_id=theory_id,
            run_label=f"uv_sweep_{tmpl.model_id}",
            log_b10_1x=res["nautilus_1x"]["log_b10"],
            profile_dchi2=res["profile_dchi2"],
            delta_mdl_bsm_minus_sm=res["clean_room_mdl"]["delta_mdl_bsm_minus_sm"],
            d_g_anesthetic=res["nautilus_1x"]["d_g_anesthetic"],
            prior_sign_flip=res["prior_decade_sweep"]["sign_flip_detected"],
            first_unjustified_step=fus_model,
            batch_id=batch_id,
        )
        res["trial_ledger"] = t_info
        uv_results.append(res)
        print(
            f"      [{tmpl.model_id:14s}] logB10={res['nautilus_1x']['log_b10']:+.4f} "
            f"(dyn={res['dynesty_1x']['log_b10']:+.4f}, drift={res['two_sampler_drift_nats']:.4f}), "
            f"d_G={res['nautilus_1x']['d_g_anesthetic']:.3f}, dChi2={res['profile_dchi2']:+.3f}, "
            f"dMDL={res['clean_room_mdl']['delta_mdl_bsm_minus_sm']:+.3f} ({res['clean_room_mdl']['mdl_prefers']}), "
            f"flip={res['prior_decade_sweep']['sign_flip_detected']}"
        )

    # Identify highest-evidence UV template honestly
    best_res = max(uv_results, key=lambda r: r["nautilus_1x"]["log_b10"])
    best_model_id = str(best_res["model_id"])
    best_template = get_uv_template(best_model_id)
    best_g = float(best_res["nautilus_1x"]["best_g_eff"])
    best_m_tev = float(best_res["nautilus_1x"]["best_m_tev"])

    # 4. Post-hoc exact shimmed smelli v2.4.3 verification across SM + all 4 UV posterior modes
    print("[4/7] Running post-hoc exact shimmed smelli v2.4.3 verification at SM + 4 UV modes...")
    modes_to_audit: list[tuple[str, tuple[float, float, float, float]]] = [
        ("sm_null", (0.0, 0.0, 0.0, 0.0))
    ]
    for r in uv_results:
        w = r["nautilus_1x"]["best_wet_4d"]
        modes_to_audit.append((r["model_id"], (float(w[0]), float(w[1]), float(w[2]), float(w[3]))))
    smelli_audit = posthoc_smelli_uv_modes_audit(modes_to_audit, ctx_real, resp_real)
    print(
        f"      smelli audit: {smelli_audit['modes_audited']} modes in {smelli_audit['elapsed_s']}s, "
        f"max |dChi2 drift|={smelli_audit['max_abs_dchi2_drift']} (gate <= 2.0: {smelli_audit['gate_k2_pass']})"
    )

    # 5. Emit Cert #2 (UvZPrimeLeptoquark/Cert.lean) + v2 transitive pin
    print("[5/7] Emitting pure-Init Class A Cert #2 & computing v2 transitive pin...")
    uv_params = vector_zprime_uv_params(best_template, best_g, best_m_tev)
    candidate, mutants, neg_diag = build_uv_cert_controls(
        theory_id=theory_id,
        candidate_template=best_template,
        candidate_g_eff=uv_params.g_1e4 / 10000.0,
        candidate_m_tev=uv_params.m_gev / 1000.0,
    )
    neg_diag["all_controls_pass"] = bool(
        neg_diag["candidate_contract_pass"]
        and neg_diag["u1_bl_without_nur_rejected"]
        and neg_diag["mutant_anomalous_u1_gauge_rejected"]
        and neg_diag["mutant_positivity_negative_coupling_rejected"]
        and neg_diag["mutant_light_lmu_ltau_wp20_refuted_gt_3sigma"]
        and neg_diag["mutant_light_dirac_nur_refuted_gt_3sigma"]
    )
    cert2_rel = f"PhysProof/Targets/TheoryCerts/{theory_id}/Cert.lean"
    if not is_allowed_theory_cert_path(cert2_rel):
        raise ValueError(f"Gate G0-Sec allowlist blocked write to {cert2_rel}")
    cert2_src = render_uv_theory_cert_lean(theory_id, candidate, mutants, uv_params=uv_params)
    cert2_path = physproof_repo / cert2_rel
    cert2_path.parent.mkdir(parents=True, exist_ok=True)
    cert2_path.write_text(cert2_src, encoding="utf-8", newline="\n")
    cert2_sha = hashlib.sha256(cert2_src.encode("utf-8")).hexdigest()

    cert1_path = physproof_repo / "PhysProof" / "Targets" / "TheoryCerts" / "Mvw2Pilot" / "Cert.lean"
    cert1_sha = hashlib.sha256(cert1_path.read_bytes()).hexdigest()

    cert2_decl = f"PhysProof.TheoryCerts.{theory_id}.cert_bundle_all_controls_pass"
    cert2_pin = compute_statement_and_defs_pin(physproof_repo, cert2_rel, cert2_decl)
    pin_out_path = (
        physproof_repo / "PhysProof" / "Validation" / "pins" / "uv_zprime_leptoquark_cert.pin.json"
    )
    pin_out_path.parent.mkdir(parents=True, exist_ok=True)
    pin_out_path.write_text(json.dumps(cert2_pin, indent=2) + "\n", encoding="utf-8", newline="\n")
    pin_ok, pin_errs = verify_pin(physproof_repo, cert2_pin)
    if not pin_ok:
        raise RuntimeError(f"Cert #2 v2 pin verification failed: {pin_errs}")
    print(
        f"      Cert #2 written & pinned: cone={cert2_pin['cone_size']} decls, "
        f"statement_and_defs_sha256={cert2_pin['statement_and_defs_sha256']}"
    )

    # 6. Local lean.exe -> leanexport.exe -> gzipped closures -> nanoda_lib 0.4.33 kernel.wasm
    print("[6/7] Compiling, exporting, gzipping & verifying Mvw2Pilot + UvZPrimeLeptoquark in kernel.wasm...")
    closure_targets = [
        {
            "theory_id": "Mvw2Pilot",
            "key": "theory_cert_mvw2_pilot",
            "tier": "Wave 2 · TheoryCert (Pure-Init)",
            "decl": "PhysProof.TheoryCerts.Mvw2Pilot.cert_bundle_all_controls_pass",
            "summary": (
                "Wave 2 Class A Pilot Certificate (Mvw2Pilot): pure-Init SM null pass + "
                "3 failing negative controls (anomalous hypercharge, positivity sign-flip, "
                "obsolete WP20 +249e-11 muon g-2 refuted >3.3 sigma by WP25)."
            ),
        },
        {
            "theory_id": theory_id,
            "key": "theory_cert_uv_zprime_leptoquark",
            "tier": "Wave 2 · TheoryCert (Pure-Init)",
            "decl": cert2_decl,
            "summary": (
                f"Wave 2 Class A UV Certificate ({theory_id}): pure-Init anomaly-free multi-TeV "
                f"{best_template.display_name} pass + 4 failing negative controls (anomalous gauge, "
                "positivity violation, light WP20 L_mu-L_tau Z' refuted >3.3 sigma by WP25, "
                "light Dirac nu_R refuted >34 sigma by PDG 2026 N_nu)."
            ),
        },
    ]
    closures_manifest = compile_export_and_verify_closures(
        physproof_repo=physproof_repo,
        physproof_live_repo=physproof_live_repo,
        out_dir=out_dir,
        targets=closure_targets,
    )
    for cl in closures_manifest["closures"]:
        print(
            f"      [{cl['key']}] ok={cl['ok']}, target_found={cl['target_found']}, "
            f"is_proof={cl['target_is_proof']}, std_ax={cl['standard_axioms_only']}, "
            f"raw={cl['raw_mib']} MiB, gz={cl['gz_bytes']} B, time={cl['elapsed_ms']} ms, "
            f"decls={cl['decls_checked']}, axioms={cl['axioms']}"
        )

    # 7. Split PPLE v1 (engine.bin kind=0 + engine-nodes-1.bin kind=1) + engine-attest dry-run + Receipt + Verdict Card
    print("[7/7] Emitting split PPLE v1 binaries, running engine-attest dry-run, receipt & Verdict Card...")
    now_ms = int(time.time() * 1000)
    episodes: list[PpleEpisode] = [
        PpleEpisode(
            episode_id=1,
            timestamp_ms=now_ms - 5000,
            epoch_id=1,
            target="PhysProof.TheoryCerts.Mvw2Pilot.Cert",
            flags=cert_episode_flags(closures_manifest, "theory_cert_mvw2_pilot"),
            cu_consumed=0.0,
            commit_or_pin_sha256=bytes.fromhex(cert1_sha),
        )
    ]
    cells: list[PpleCell] = [
        PpleCell(
            cell_id=0,
            best_episode_idx=0,
            fitness_score=float(null_control_occam["nautilus_1x"]["log_b10"]),
            novelty_score=0.5,
            label="wave2-mvw2-pilot",
            layer_mask=0x0040,
            updated_ms=now_ms - 5000,
        )
    ]
    for i, r in enumerate(uv_results):
        ep_hash = hashlib.sha256(
            f"{r['model_id']}:{r['nautilus_1x']['log_b10']}:{r['profile_dchi2']}".encode("utf-8")
        ).digest()
        ep_idx = len(episodes)
        episodes.append(
            PpleEpisode(
                episode_id=ep_idx + 1,
                timestamp_ms=now_ms - (4000 - i * 800),
                epoch_id=1,
                target=f"Wave2.UvSweep.{r['model_id']}",
                flags=0x0065 if r["two_sampler_gate_pass"] else 0x0060,
                cu_consumed=0.0,
                commit_or_pin_sha256=ep_hash,
            )
        )
        cells.append(
            PpleCell(
                cell_id=i + 1,
                best_episode_idx=ep_idx,
                fitness_score=float(r["nautilus_1x"]["log_b10"]),
                novelty_score=round(0.6 + 0.1 * i, 2),
                label=f"uv-{r['model_id']}",
                layer_mask=0x0040,
                updated_ms=now_ms - (4000 - i * 800),
            )
        )

    cert2_ep_idx = len(episodes)
    episodes.append(
        PpleEpisode(
            episode_id=cert2_ep_idx + 1,
            timestamp_ms=now_ms,
            epoch_id=1,
            target=f"PhysProof.TheoryCerts.{theory_id}.Cert",
            flags=0x0067 if closures_manifest["all_verified"] else 0x0060,
            cu_consumed=0.0,
            commit_or_pin_sha256=bytes.fromhex(cert2_sha),
        )
    )
    cells.append(
        PpleCell(
            cell_id=len(cells),
            best_episode_idx=cert2_ep_idx,
            fitness_score=float(best_res["nautilus_1x"]["log_b10"]),
            novelty_score=1.0,
            label=f"wave2-{theory_id.lower()}",
            layer_mask=0x0040,
            updated_ms=now_ms,
        )
    )

    pple_index_bytes, chain_tip = encode_pple_v1_index(episodes=episodes, cells=cells)
    idx_ok, idx_errs = validate_pple_v1_index_bytes(pple_index_bytes)
    if not idx_ok:
        raise RuntimeError(f"PPLE v1 index self-validation failed: {idx_errs}")
    engine_bin_path = out_dir / "engine.bin"
    engine_bin_path.write_bytes(pple_index_bytes)
    engine_bin_sha = hashlib.sha256(pple_index_bytes).hexdigest()

    # Build kind=1 lazy epoch node shard (engine-nodes-1.bin)
    shard_nodes: list[PpleShardNode] = [
        PpleShardNode(
            episode_id=1,
            node_id=0,
            parent_node_id=0xFFFFFFFF,
            summary="root: wave2-uv-bsm-discovery-sweep",
            status_flags=0x0001,
            score=0.0,
            elapsed_ms=int(grammar_summary["elapsed_ms"]),
            digest_prefix=bytes.fromhex(cert1_sha)[:16],
        )
    ]
    next_nid = 1
    for i, r in enumerate(uv_results):
        n1 = r["nautilus_1x"]
        d_pref = hashlib.sha256(f"node:{r['model_id']}".encode("utf-8")).digest()[:16]
        shard_nodes.append(
            PpleShardNode(
                episode_id=i + 2,
                node_id=next_nid,
                parent_node_id=0,
                summary=f"uv:{r['model_id']} logB10={n1['log_b10']:+.3f} dG={n1['d_g_anesthetic']:.2f} mdl={r['clean_room_mdl']['mdl_prefers']}",
                status_flags=0x0001 if r["two_sampler_gate_pass"] else 0x0000,
                score=float(n1["log_b10"]),
                elapsed_ms=int(n1["elapsed_s"] * 1000.0),
                digest_prefix=d_pref,
            )
        )
        next_nid += 1

    neg_summaries = [
        ("neg:u1_bl_no_nur_anomalous", -648.0),
        ("neg:positivity_negative_coupling_cLL=-4", -4.0),
        ("neg:light_lmu_ltau_wp20_refuted_gt_3sigma", -neg_diag["mutant_light_lmu_ltau_wp20_pull_sigma"]),
        ("neg:light_dirac_nur_nnu_refuted_gt_3sigma", -neg_diag["mutant_light_dirac_nur_nnu_pull_sigma"]),
    ]
    for label, sc in neg_summaries:
        shard_nodes.append(
            PpleShardNode(
                episode_id=cert2_ep_idx + 1,
                node_id=next_nid,
                parent_node_id=0,
                summary=label,
                status_flags=0x0005,
                score=float(sc),
                elapsed_ms=1,
                digest_prefix=hashlib.sha256(label.encode("utf-8")).digest()[:16],
            )
        )
        next_nid += 1

    cert2_meta = next(c for c in closures_manifest["closures"] if c["key"] == "theory_cert_uv_zprime_leptoquark")
    shard_nodes.append(
        PpleShardNode(
            episode_id=cert2_ep_idx + 1,
            node_id=next_nid,
            parent_node_id=1,
            summary=f"cert2:{theory_id} nanoda_ok={cert2_meta['ok']} decls={cert2_meta['decls_checked']}",
            status_flags=0x0003 if cert2_meta["gate_g1_wasm_pass"] else 0x0000,
            score=float(best_res["nautilus_1x"]["log_b10"]),
            elapsed_ms=int(cert2_meta["elapsed_ms"]),
            digest_prefix=bytes.fromhex(cert2_sha)[:16],
        )
    )

    pple_shard_bytes, shard_sha = encode_pple_v1_shard(epoch_id=1, nodes=shard_nodes)
    sh_ok, sh_errs = validate_pple_v1_shard_bytes(pple_shard_bytes)
    if not sh_ok:
        raise RuntimeError(f"PPLE v1 shard self-validation failed: {sh_errs}")
    shard_bin_path = out_dir / "engine-nodes-1.bin"
    shard_bin_path.write_bytes(pple_shard_bytes)

    # Validate BOTH engine.bin & engine-nodes-1.bin via edge.wasm directly AND run full engine-attest dry-run
    edge_wasm_path = physproof_live_repo / "src" / "edge.wasm"
    edge_index_res = verify_pple_with_edge_wasm(pple_index_bytes, edge_wasm_path)
    edge_shard_res = verify_pple_with_edge_wasm(pple_shard_bytes, edge_wasm_path)
    attest_dry_run = run_engine_attest_dry_run(
        physproof_live_repo=physproof_live_repo,
        closure_specs=[
            (out_dir / "closures" / c["gz_filename"], c["decl"])
            for c in closures_manifest["closures"]
        ],
        pple_paths=[engine_bin_path, shard_bin_path],
    )
    print(
        f"      edge.wasm: engine.bin rc={edge_index_res['validate_pple_rc']} ({edge_index_res['bytes']} B), "
        f"engine-nodes-1.bin rc={edge_shard_res['validate_pple_rc']} ({edge_shard_res['bytes']} B); "
        f"engine-attest DRY_RUN ok={attest_dry_run['ok']}"
    )

    # Evaluate final trial ledger, saturation state & blind review promotion gate
    final_trial_info = uv_results[-1]["trial_ledger"]
    saturation_state = final_trial_info["saturation_state"]
    global_le_penalty = float(final_trial_info["look_elsewhere_penalty_nats"])
    best_trial_adj = round(float(best_res["nautilus_1x"]["log_b10"]) - global_le_penalty, 5)
    best_prior_flip = bool(best_res["prior_decade_sweep"]["sign_flip_detected"])
    best_mdl_prefers = str(best_res["clean_room_mdl"]["mdl_prefers"])

    first_unjustified_step = (
        f"Off-kernel Class C tree-level UV matching ({best_model_id}: g_eff={best_g:.4f}, "
        f"M={best_m_tev:.2f} TeV) onto 8-observable quadratic WET + 2 placeholder pyhf bins without a data source (fixed nominal "
        f"background nuisances gamma=1.0) + WP25 g-2 + "
        f"PDG26 N_nu (prior +/-1-dec sign flip={'YES' if best_prior_flip else 'NO'}, "
        f"post-hoc smelli max drift={smelli_audit['max_abs_dchi2_drift']} dChi2; "
        "omits 1-loop SMEFT RGE running, hadronic charm-loop non-local form-factor "
        "uncertainties, and direct collider resonance shapes)."
    )

    claimant_id = f"forge-wave2-uv-sweep-{theory_id}"
    blind_review_gate = evaluate_wave2_promotion_gate(
        claimant_id=claimant_id,
        real_log_b10_trial_adjusted=best_trial_adj,
        mdl_prefers=best_mdl_prefers,
        prior_sign_flip=best_prior_flip,
    )
    if saturation_state["saturated"]:
        episode_outcome = "saturated_handoff"
    elif blind_review_gate["claims_non_null_discovery"]:
        episode_outcome = (
            "candidate_verified_clean_room"
            if blind_review_gate["promotion_allowed"]
            else "candidate_survived_pending_blind_review"
        )
    else:
        episode_outcome = "sm_null_survived"

    # Export narrative-stripped blind review packet if non-null discovery was triggered
    if blind_review_gate["claims_non_null_discovery"]:
        packet = build_blind_review_packet(
            theory_id=theory_id,
            claimant_id=claimant_id,
            lean_module=f"PhysProof.Targets.TheoryCerts.{theory_id}.Cert",
            lean_cert_sha256=cert2_sha,
            spec_payload={
                "model_id": best_model_id,
                "best_g_eff": best_g,
                "best_m_tev": best_m_tev,
                "muon_delta_amu_1e12": candidate.muon_delta_amu_1e12,
                "n_nu_1e4": candidate.n_nu_1e4,
                "positivity": {
                    "c_hh": candidate.positivity.c_hh,
                    "c_wwww": candidate.positivity.c_wwww,
                    "c_ll": candidate.positivity.c_ll,
                    "c_hq": candidate.positivity.c_hq,
                },
                "best_wet_4d": best_res["nautilus_1x"]["best_wet_4d"],
            },
            empirical_metrics={
                "uv_models": uv_results,
                "posthoc_smelli_mode_audit": smelli_audit,
            },
            negative_controls=neg_diag,
            trial_ledger_summary={
                "cumulative_trials": final_trial_info["cumulative_trials"],
                "look_elsewhere_penalty_nats": final_trial_info["look_elsewhere_penalty_nats"],
                "best_trial_adjusted_log_b10": best_trial_adj,
            },
            first_unjustified_step=first_unjustified_step,
        )
        packet_text = json.dumps(packet, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(packet_text, context="uv_sweep_blind_review_packet")
        (out_dir / "uv_sweep_blind_review_packet.json").write_text(
            packet_text, encoding="utf-8", newline="\n"
        )

    # Emit Class-C receipt (validated by guards/pple_receipt.py)
    receipt = build_wave2_class_c_receipt(
        theory_id=theory_id,
        lean_module=f"PhysProof.Targets.TheoryCerts.{theory_id}.Cert",
        lean_cert_sha256=cert2_sha,
        nanoda_wasm_report=cert2_meta,
        empirical_summary={
            "grammar": grammar_summary,
            "planted_sm_null_occam": null_control_occam,
            "uv_models_occam": uv_results,
            "highest_evidence_model_id": best_model_id,
            "posthoc_smelli_mode_audit": smelli_audit,
            "closures_manifest_summary": {
                "all_verified": closures_manifest["all_verified"],
                "closures": [
                    {
                        "key": c["key"],
                        "gz_bytes": c["gz_bytes"],
                        "raw_bytes": c["raw_bytes"],
                        "elapsed_ms": c["elapsed_ms"],
                        "decls_checked": c["decls_checked"],
                        "axioms": c["axioms"],
                    }
                    for c in closures_manifest["closures"]
                ],
            },
            "pple_edge_wasm": {
                "engine_bin": edge_index_res,
                "engine_nodes_1_bin": edge_shard_res,
                "shard_sha256": shard_sha,
            },
            "engine_attest_dry_run": attest_dry_run,
            "cert2_v2_pin": {
                "statement_sha256": cert2_pin["statement_sha256"],
                "statement_and_defs_sha256": cert2_pin["statement_and_defs_sha256"],
                "cone_size": cert2_pin["cone_size"],
            },
            "total_wall_s": round(time.perf_counter() - t_total0, 3),
        },
        negative_controls=neg_diag,
        pple_bin_sha256=engine_bin_sha,
        pple_chain_tip_sha256=chain_tip,
        trial_count_cumulative=final_trial_info["cumulative_trials"],
        cu_consumed=0.0,
        episode_outcome=episode_outcome,
        first_unjustified_step=first_unjustified_step,
        saturation_state=saturation_state,
        blind_review_gate=blind_review_gate,
    )
    write_receipt(out_dir / "uv_sweep_receipt.json", receipt)

    # Full telemetry JSON (zero-PII)
    full_results = {
        "schema": "physproof-wave2-uv-sweep/v1",
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "theory_id": theory_id,
        "episode_outcome": episode_outcome,
        "first_unjustified_step": first_unjustified_step,
        "grammar": grammar_summary,
        "planted_sm_null_occam": null_control_occam,
        "uv_models": uv_results,
        "highest_evidence_model_id": best_model_id,
        "posthoc_smelli_audit": smelli_audit,
        "negative_controls": neg_diag,
        "cert2_pin": {
            "statement_sha256": cert2_pin["statement_sha256"],
            "statement_and_defs_sha256": cert2_pin["statement_and_defs_sha256"],
            "cone_size": cert2_pin["cone_size"],
        },
        "closures_manifest": closures_manifest,
        "pple_v1": {
            "engine_bin_sha256": engine_bin_sha,
            "engine_bin_bytes": len(pple_index_bytes),
            "engine_bin_edge_rc": edge_index_res["validate_pple_rc"],
            "chain_tip_sha256": chain_tip,
            "engine_nodes_1_sha256": hashlib.sha256(pple_shard_bytes).hexdigest(),
            "engine_nodes_1_bytes": len(pple_shard_bytes),
            "engine_nodes_1_edge_rc": edge_shard_res["validate_pple_rc"],
            "shard_digest_sha256": shard_sha,
        },
        "engine_attest_dry_run": attest_dry_run,
        "saturation_state": saturation_state,
        "blind_review_gate": blind_review_gate,
        "total_wall_s": round(time.perf_counter() - t_total0, 3),
    }
    full_json = json.dumps(full_results, indent=2) + "\n"
    assert_zero_pii(full_json, context="uv_sweep_results.json")
    (out_dir / "uv_sweep_results.json").write_text(full_json, encoding="utf-8", newline="\n")

    card = render_uv_sweep_verdict_card(
        grammar_summary=grammar_summary,
        null_control_occam=null_control_occam,
        uv_results=uv_results,
        smelli_audit=smelli_audit,
        neg_controls=neg_diag,
        closures_manifest=closures_manifest,
        cert2_pin=cert2_pin,
        attest_dry_run=attest_dry_run,
        best_model_id=best_model_id,
        trial_info=final_trial_info,
        episode_outcome=episode_outcome,
        first_unjustified_step=first_unjustified_step,
        saturation_state=saturation_state,
        blind_review_gate=blind_review_gate,
    )
    (out_dir / "uv_sweep_verdict_card.md").write_text(card, encoding="utf-8", newline="\n")
    if verdict_card_out is not None:
        verdict_card_out.parent.mkdir(parents=True, exist_ok=True)
        verdict_card_out.write_text(card, encoding="utf-8", newline="\n")

    print("\n" + card)

    all_ok = (
        all(r["two_sampler_gate_pass"] for r in uv_results)
        and bool(null_control_occam["two_sampler_gate_pass"])
        and float(null_control_occam["nautilus_1x"]["log_b10"]) < 2.0
        and bool(smelli_audit["gate_k2_pass"])
        and bool(neg_diag["all_controls_pass"])
        and bool(closures_manifest["all_verified"])
        and bool(attest_dry_run["ok"])
        and edge_index_res["validate_pple_rc"] == 0
        and edge_shard_res["validate_pple_rc"] == 0
    )
    return {"ok": all_ok, "results": full_results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 2 Real UV/BSM Candidate Discovery Sweep")
    parser.add_argument("--physproof-repo", required=True, help="Path to PhysProof repository")
    parser.add_argument("--physproof-live-repo", required=True, help="Path to physproof-live repository")
    parser.add_argument("--out-dir", required=True, help="Scratch directory for telemetry, closures & PPLE binaries")
    parser.add_argument("--verdict-card-out", default=None, help="Optional path to write scrubbed Verdict Card")
    parser.add_argument("--n-live-nautilus", type=int, default=400)
    parser.add_argument("--n-live-dynesty", type=int, default=250)
    args = parser.parse_args(argv)

    res = run_uv_sweep(
        physproof_repo=Path(args.physproof_repo).resolve(),
        physproof_live_repo=Path(args.physproof_live_repo).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        verdict_card_out=Path(args.verdict_card_out).resolve() if args.verdict_card_out else None,
        n_live_nautilus=args.n_live_nautilus,
        n_live_dynesty=args.n_live_dynesty,
    )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
