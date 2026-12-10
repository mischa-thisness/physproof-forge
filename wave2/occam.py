"""Stage 2 Anti-Epicycle 4-Diagnostic Occam Panel & Persistent Trial-Factor Ledger.

Enforces every statistical firewall from `CNL-20261208-2E61`:
  1. Two-sampler independent nested-sampling cross-check (`nautilus-sampler v1.0.6`
     vs. `dynesty v3.2.0`) asserting `|logZ_nautilus - logZ_dynesty| <= 1.5 nats`.
  2. `+/- 1`-decade prior-width `log B_10` sensitivity sweep (`0.1x`, `1x`, `10x`
     prior half-width), explicitly flagging any sign flip under prior scaling.
  3. `anesthetic v2.16.0` Bayesian Model Dimensionality (`d_G`) & `D_KL`.
  4. Profile `dChi2` + Clean-Room MIT Minimum Description Length (MDL; zero ESR code)
     + Persistent Look-Elsewhere Trial-Factor Ledger (`trials_ledger.json`).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from guards.saturation import evaluate_wave2_saturation


def compute_clean_room_mdl(
    *,
    max_log_likelihood: float,
    n_free_params: int,
    n_observations: int,
    operator_grammar_depth: int,
    fisher_diag_eigenvalues: np.ndarray | None = None,
) -> dict[str, float]:
    """Clean-room MIT MDL score (Rissanen two-part / BIC-Fisher code length in nats).

    Zero code derived from `DeaglanBartlett/ESR`.
      L_total = -log L_max + (k/2) * log(N) + k * log(2) + grammar_bits * ln(2)
                + 0.5 * sum(log(max(1.0, I_ii))) [precision cost when Fisher provided]
    """
    n_eff = max(2, int(n_observations))
    k = max(0, int(n_free_params))
    data_nll = -float(max_log_likelihood)
    param_bic_term = 0.5 * k * math.log(n_eff)
    grammar_nats = max(0, int(operator_grammar_depth)) * math.log(2.0)
    fisher_nats = 0.0
    if fisher_diag_eigenvalues is not None and len(fisher_diag_eigenvalues) > 0:
        fisher_nats = 0.5 * float(np.sum(np.log(np.maximum(1.0, fisher_diag_eigenvalues))))
    total_nats = data_nll + param_bic_term + grammar_nats + fisher_nats
    return {
        "mdl_total_nats": round(total_nats, 5),
        "data_nll_nats": round(data_nll, 5),
        "param_bic_nats": round(param_bic_term, 5),
        "grammar_nats": round(grammar_nats, 5),
        "fisher_precision_nats": round(fisher_nats, 5),
    }


def run_nautilus_evidence(
    loglike_batch: Callable[[np.ndarray], np.ndarray],
    *,
    ndim: int,
    prior_half_width: float,
    n_live: int = 400,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Run vectorized `nautilus-sampler v1.0.6` (MIT) + `anesthetic v2.16.0` (MIT) diagnostics."""
    from anesthetic import NestedSamples  # type: ignore
    from nautilus import Prior, Sampler  # type: ignore

    prior = Prior()
    for i in range(ndim):
        prior.add_parameter(f"c{i}", dist=(-prior_half_width, prior_half_width))

    t0 = time.perf_counter()
    sampler = Sampler(
        prior,
        loglike_batch,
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
    best_theta = points[best_idx].astype(np.float64)
    best_ll = float(log_l[best_idx])

    # Compute anesthetic Bayesian Model Dimensionality d_G and D_KL via weighted posterior
    # Exact definitions (Handley & Lemos 2019, arXiv:1903.06682):
    #   logZ = sampler.log_z
    #   <logL> = sum(w * logL)
    #   D_KL = <logL> - logZ
    #   d_G = 2 * Var_P(logL) = 2 * sum(w * (logL - <logL>)^2)
    log_z = float(sampler.log_z)
    mean_ll = float(np.sum(weights * log_l))
    var_ll = float(np.sum(weights * (log_l - mean_ll) ** 2))
    d_kl = mean_ll - log_z
    d_g = 2.0 * var_ll

    # Cross-check with anesthetic.MCMCSamples / NestedSamples container
    from anesthetic import MCMCSamples  # type: ignore

    anes = MCMCSamples(
        data=points,
        columns=[f"c{i}" for i in range(ndim)],
        weights=weights,
        logL=log_l,
    )
    anes_d_g = 2.0 * float(anes.logL.var())

    # Top posterior modes (highest logL distinct samples separated by >= 0.05)
    order = np.argsort(log_l)[::-1]
    modes: list[np.ndarray] = []
    for idx in order:
        cand = points[idx]
        if all(float(np.linalg.norm(cand - m)) >= 0.05 for m in modes):
            modes.append(cand.copy())
        if len(modes) >= 3:
            break

    return {
        "sampler": "nautilus-sampler==1.0.6",
        "log_z": log_z,
        "n_eff": float(sampler.n_eff),
        "n_like": int(sampler.n_like),
        "elapsed_s": round(elapsed_s, 3),
        "max_log_l": best_ll,
        "best_theta": best_theta,
        "modes": modes,
        "d_kl_nats": round(d_kl, 5),
        "d_g_handley": round(d_g, 5),
        "d_g_anesthetic": round(anes_d_g, 5),
    }


def run_dynesty_evidence(
    loglike_scalar: Callable[[np.ndarray], float],
    *,
    ndim: int,
    prior_half_width: float,
    nlive: int = 250,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Run independent `dynesty v3.2.0` (MIT) nested sampler for K2 cross-check."""
    import dynesty  # type: ignore

    rng = np.random.default_rng(seed)

    def ptform(u: np.ndarray) -> np.ndarray:
        return (2.0 * np.asarray(u, dtype=np.float64) - 1.0) * prior_half_width

    t0 = time.perf_counter()
    sampler = dynesty.NestedSampler(
        loglike_scalar,
        ptform,
        ndim=ndim,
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


def run_occam_4diagnostic_panel(
    *,
    loglike_batch: Callable[[np.ndarray], np.ndarray],
    loglike_scalar: Callable[[np.ndarray], float],
    sm_log_l: float,
    ndim: int,
    n_observations: int,
    base_prior_half_width: float = 1.0,
    n_live_nautilus: int = 400,
    n_live_dynesty: int = 250,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Execute the full CNL-20261208-2E61 4-diagnostic Occam & anti-epicycle panel."""
    # 1. Baseline 1x prior width: nautilus + independent dynesty cross-check
    naut_1x = run_nautilus_evidence(
        loglike_batch,
        ndim=ndim,
        prior_half_width=base_prior_half_width,
        n_live=n_live_nautilus,
        seed=seed,
    )
    dyn_1x = run_dynesty_evidence(
        loglike_scalar,
        ndim=ndim,
        prior_half_width=base_prior_half_width,
        nlive=n_live_dynesty,
        seed=seed + 1,
    )
    sampler_drift_nats = abs(naut_1x["log_z"] - dyn_1x["log_z"])

    # 2. +/- 1 decade prior-width sensitivity sweep (0.1x, 1x, 10x)
    naut_01x = run_nautilus_evidence(
        loglike_batch,
        ndim=ndim,
        prior_half_width=base_prior_half_width * 0.1,
        n_live=max(200, n_live_nautilus // 2),
        seed=seed + 2,
    )
    naut_10x = run_nautilus_evidence(
        loglike_batch,
        ndim=ndim,
        prior_half_width=base_prior_half_width * 10.0,
        n_live=max(250, n_live_nautilus // 2),
        seed=seed + 3,
    )

    log_b10_01x = naut_01x["log_z"] - sm_log_l
    log_b10_1x = naut_1x["log_z"] - sm_log_l
    log_b10_10x = naut_10x["log_z"] - sm_log_l
    signs = {
        1 if v > 0 else (-1 if v < 0 else 0)
        for v in (log_b10_01x, log_b10_1x, log_b10_10x)
    }
    prior_sign_flip = (1 in signs) and (-1 in signs)

    # 3. Profile dChi2 & clean-room MIT MDL (comparing SM null vs 4D WET BSM)
    profile_dchi2 = 2.0 * (naut_1x["max_log_l"] - sm_log_l)
    mdl_sm = compute_clean_room_mdl(
        max_log_likelihood=sm_log_l,
        n_free_params=0,
        n_observations=n_observations,
        operator_grammar_depth=0,
    )
    mdl_bsm = compute_clean_room_mdl(
        max_log_likelihood=naut_1x["max_log_l"],
        n_free_params=ndim,
        n_observations=n_observations,
        operator_grammar_depth=ndim,
    )

    return {
        "sm_log_l": round(sm_log_l, 5),
        "nautilus_1x": {
            "log_z": round(naut_1x["log_z"], 5),
            "log_b10": round(log_b10_1x, 5),
            "n_eff": round(naut_1x["n_eff"], 1),
            "n_like": naut_1x["n_like"],
            "elapsed_s": naut_1x["elapsed_s"],
            "d_kl_nats": naut_1x["d_kl_nats"],
            "d_g_anesthetic": naut_1x["d_g_anesthetic"],
        },
        "dynesty_1x": {
            "log_z": round(dyn_1x["log_z"], 5),
            "log_z_err": round(dyn_1x["log_z_err"], 5),
            "log_b10": round(dyn_1x["log_z"] - sm_log_l, 5),
            "n_like": dyn_1x["n_like"],
            "elapsed_s": dyn_1x["elapsed_s"],
        },
        "two_sampler_drift_nats": round(sampler_drift_nats, 5),
        "two_sampler_gate_pass": sampler_drift_nats <= 1.5,
        "prior_decade_sweep": {
            "prior_0_1x_log_b10": round(log_b10_01x, 5),
            "prior_1_0x_log_b10": round(log_b10_1x, 5),
            "prior_10_0x_log_b10": round(log_b10_10x, 5),
            "sign_flip_detected": prior_sign_flip,
        },
        "profile_dchi2": round(profile_dchi2, 5),
        "clean_room_mdl": {
            "sm_null": mdl_sm,
            "bsm_4d_wet": mdl_bsm,
            "delta_mdl_bsm_minus_sm": round(mdl_bsm["mdl_total_nats"] - mdl_sm["mdl_total_nats"], 5),
            "mdl_prefers": "SM_NULL" if mdl_sm["mdl_total_nats"] <= mdl_bsm["mdl_total_nats"] else "BSM_4D_WET",
        },
        "best_theta": [round(float(x), 5) for x in naut_1x["best_theta"]],
        "modes": naut_1x["modes"],
    }


def record_trial_ledger(
    ledger_path: Path,
    *,
    theory_id: str,
    run_label: str,
    log_b10_1x: float,
    profile_dchi2: float,
    delta_mdl_bsm_minus_sm: float | None = None,
    d_g_anesthetic: float | None = None,
    prior_sign_flip: bool | None = None,
    first_unjustified_step: str | None = None,
    batch_id: str | None = None,
    saturation_patience: int = 3,
    max_cumulative_trials: int = 32,
) -> dict[str, Any]:
    """Append episode to persistent global trial-factor ledger and evaluate saturation."""
    if ledger_path.is_file():
        doc = json.loads(ledger_path.read_text(encoding="utf-8"))
    else:
        doc = {"schema": "physproof-forge-trial-ledger/v1", "cumulative_trials": 0, "entries": []}

    doc["cumulative_trials"] = int(doc.get("cumulative_trials", 0)) + 1
    n_trials = doc["cumulative_trials"]
    look_elsewhere_penalty_nats = math.log(max(1, n_trials))
    entry: dict[str, Any] = {
        "trial_index": n_trials,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "theory_id": theory_id,
        "run_label": run_label,
        "log_b10_1x": round(log_b10_1x, 5),
        "log_b10_trial_adjusted": round(log_b10_1x - look_elsewhere_penalty_nats, 5),
        "profile_dchi2": round(profile_dchi2, 5),
    }
    if delta_mdl_bsm_minus_sm is not None:
        entry["delta_mdl_bsm_minus_sm"] = round(float(delta_mdl_bsm_minus_sm), 5)
    if d_g_anesthetic is not None:
        entry["d_g_anesthetic"] = round(float(d_g_anesthetic), 5)
    if prior_sign_flip is not None:
        entry["prior_sign_flip"] = bool(prior_sign_flip)
    if first_unjustified_step:
        entry["first_unjustified_step"] = first_unjustified_step.strip()
    if batch_id:
        entry["batch_id"] = batch_id.strip()

    doc["entries"].append(entry)
    # Retroactively update uniform global look-elsewhere adjusted log B_10 across all ledger entries
    for past in doc["entries"]:
        if "log_b10_1x" in past:
            past["log_b10_trial_adjusted"] = round(
                float(past["log_b10_1x"]) - look_elsewhere_penalty_nats, 5
            )
    saturation = evaluate_wave2_saturation(
        doc["entries"],
        patience=saturation_patience,
        max_cumulative_trials=max_cumulative_trials,
    ).to_dict()
    doc["saturation_state"] = saturation
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return {
        "cumulative_trials": n_trials,
        "look_elsewhere_penalty_nats": round(look_elsewhere_penalty_nats, 5),
        "latest_entry": entry,
        "saturation_state": saturation,
    }
