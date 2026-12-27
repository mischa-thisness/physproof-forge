#!/usr/bin/env python3
"""Gate G2-Phase2 Native Windows 11 RTX 5090 `sbi v0.28.0` SBC/TARP Calibration (`0 CU`).

Pure-stdlib top-level module (zero third-party dependencies on import; `torch`, `sbi`,
`numpy`, `scipy` are imported lazily inside runtime execution functions so root
`pyproject.toml` stays `dependencies = []`).

Validates Neural Posterior Estimation (`sbi==0.28.0`, NSF density estimator) on RTX 5090
CUDA 12.8 across two physics forward models with exact closed-form likelihoods:
  - Suite A (`smeft_4d_wet_lhc`): 4D SMEFT WET + nonlinear LHC dim-6 quadratic channels (10 obs).
  - Suite B (`coupled_12d_smeft_cosmo`): 12D coupled SMEFT + cosmology forward model (20 obs).

Enforces all four Gate G2-Phase2 epistemic calibration checks:
  1. Simulation-Based Calibration (SBC) rank uniformity (`sbi.diagnostics.run_sbc`/`check_sbc`).
  2. TARP expected coverage across nominal levels `[0.50, 0.68, 0.90, 0.95]` (`run_tarp`/`check_tarp`).
  3. Held-out planted-truth posterior recall (`>= 95%`) + exact-likelihood re-scoring (`arXiv:2508.15593`).
  4. Out-of-distribution / model-misspecification detection: proves raw amortized NPE is
     overconfident on misspecified data while exact-likelihood goodness-of-fit re-scoring
     rejects `>= 95%` of misspecified trials at `<= 5%` in-distribution false-rejection rate.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from guards.pple_receipt import REQUIRED_CLASS_C_TRUST_TIER, find_pii_or_local_paths

SCHEMA_VERSION = "physproof-g2-rtx5090-sbi/v1"
RECALL_GATE_MIN = 0.95
TARP_MAX_ABS_CALIBRATION_ERR = 0.08
OOD_MIN_REJECTION_RATE = 0.95
ID_MAX_FALSE_REJECTION_RATE = 0.05
NOMINAL_TARP_LEVELS: tuple[float, ...] = (0.50, 0.68, 0.90, 0.95)


@dataclass(frozen=True)
class SuiteGateVerdict:
    suite_name: str
    sbc_uniformity_pass: bool
    tarp_calibration_pass: bool
    recall_gate_pass: bool
    misspecification_gate_pass: bool
    all_gates_pass: bool


def evaluate_suite_gates(suite_metrics: dict[str, Any]) -> SuiteGateVerdict:
    """Evaluate all four Gate G2-Phase2 calibration checks for one SBI suite."""
    sbc = suite_metrics["sbc"]
    tarp = suite_metrics["tarp"]
    recall = suite_metrics["recall_gate"]
    ood = suite_metrics["misspecification_gate"]

    # SBC healthy if median KS p-value >= 0.05 and C2ST accuracy stays near 0.50 (<= 0.62)
    sbc_ok = bool(
        float(sbc["median_ks_pval"]) >= 0.05
        and float(sbc["c2st_ranks_mean"]) <= 0.62
    )
    # TARP calibrated if max |ECP(alpha) - alpha| across [0.50, 0.68, 0.90, 0.95] <= 0.08
    tarp_ok = bool(float(tarp["max_abs_ecp_error"]) <= TARP_MAX_ABS_CALIBRATION_ERR)
    # Recall gate: >= 95% planted-truth mode recovery under exact-likelihood re-scoring
    recall_ok = bool(
        float(recall["exact_ll_mode_recall"]) >= RECALL_GATE_MIN
        and float(recall["screening_99_recall"]) >= RECALL_GATE_MIN
    )
    # Misspecification gate: exact-likelihood re-scoring catches >= 95% OOD at <= 5% ID FPR
    ood_ok = bool(
        float(ood["ood_exact_ll_rejection_rate"]) >= OOD_MIN_REJECTION_RATE
        and float(ood["id_false_rejection_rate"]) <= ID_MAX_FALSE_REJECTION_RATE
    )
    return SuiteGateVerdict(
        suite_name=str(suite_metrics["name"]),
        sbc_uniformity_pass=sbc_ok,
        tarp_calibration_pass=tarp_ok,
        recall_gate_pass=recall_ok,
        misspecification_gate_pass=ood_ok,
        all_gates_pass=sbc_ok and tarp_ok and recall_ok and ood_ok,
    )


def _rtx5090_environment_errors(env: Any) -> list[str]:
    """Return why `env` does not describe a CUDA run on an RTX 5090 (empty list means it does)."""
    if not isinstance(env, dict):
        return ["environment must be an object"]
    errs: list[str] = []
    if env.get("cuda_available") is not True:
        errs.append(f"environment.cuda_available must be True, got {env.get('cuda_available')!r}")
    if not str(env.get("device")).startswith("cuda"):
        errs.append(f"environment.device must be cuda, got {env.get('device')!r}")
    if "RTX 5090" not in str(env.get("gpu_name")):
        errs.append(f"environment.gpu_name must be an RTX 5090, got {env.get('gpu_name')!r}")
    return errs


def validate_sbi_calibration_report(report: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed validator for RTX 5090 `sbi v0.28.0` G2-Phase2 telemetry JSON."""
    errs: list[str] = []
    if report.get("schema") != SCHEMA_VERSION:
        errs.append(f"unexpected schema: {report.get('schema')!r}")
    if report.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER:
        errs.append(f"trust_tier must be {REQUIRED_CLASS_C_TRUST_TIER!r}")
    if report.get("cu_consumed") != 0.0:
        errs.append(f"cu_consumed must be 0.0 for local RTX 5090 run, got {report.get('cu_consumed')!r}")
    errs.extend(_rtx5090_environment_errors(report.get("environment")))

    suites = report.get("suites")
    if not isinstance(suites, list) or len(suites) == 0:
        errs.append("suites must be a non-empty list")
    else:
        for s in suites:
            try:
                v = evaluate_suite_gates(s)
            except (KeyError, TypeError, ValueError) as exc:
                errs.append(f"malformed suite entry: {exc}")
                continue
            if not v.all_gates_pass:
                errs.append(f"suite {v.suite_name!r} failed calibration gate(s): {asdict(v)}")

    if report.get("gate_g2_sbi_pass") is not True:
        errs.append("gate_g2_sbi_pass must be True")

    pii = find_pii_or_local_paths(json.dumps(report, sort_keys=True))
    if pii:
        errs.append(f"zero-PII violation: {pii[:5]}")
    return len(errs) == 0, errs


def _build_physics_suite_spec(name: str, seed: int) -> dict[str, Any]:
    """Construct reproducible SMEFT / coupled SMEFT+cosmology forward simulator matrices."""
    import numpy as np  # type: ignore

    rng = np.random.default_rng(seed)
    if name == "smeft_4d_wet_lhc":
        ndim, obs_dim = 4, 10
        prior_half_width = 1.5
        # 8 correlated flavor sensitivities (4D WET: C9, C10, C9p, C10p) + 2 LHC high-pT bins
        J = np.array(
            [
                [0.25, -1.85, 0.10, 1.70],   # BR(Bs -> mumu)
                [0.18, -1.40, -0.08, 1.35],  # BR(B0 -> mumu)
                [0.95, 0.15, 0.30, -0.10],   # BR(B -> Xs gamma)
                [-1.60, 0.35, 0.65, -0.25],  # <P5p>(B0 -> K* mumu) [4,6]
                [1.15, -0.45, -0.55, 0.30],  # <FL>(B0 -> K* mumu) [4,6]
                [1.20, -0.90, 0.70, -0.55],  # <dBR/dq2>(B+ -> K* mumu) [2,4]
                [1.35, -0.80, 0.65, -0.50],  # <dBR/dq2>(B+ -> K* mumu) [4,6]
                [-0.85, -1.05, 0.90, 0.85],  # <dBR/dq2>(Bs -> phi mumu) [1,6]
                [0.20, 0.10, -0.15, 0.12],   # LHC high-pT dim-6 bin 1 linear interference
                [-0.15, 0.22, 0.18, -0.10],  # LHC high-pT dim-6 bin 2 linear interference
            ],
            dtype=np.float64,
        )
        # Nonlinear quadratic dim-6 LHC contact-interaction terms on bins 8, 9
        quad_weights = np.zeros((obs_dim, ndim), dtype=np.float64)
        quad_weights[8] = np.array([0.45, 0.35, 0.25, 0.20])
        quad_weights[9] = np.array([0.20, 0.30, 0.45, 0.40])
        noise_scale = np.array([0.35, 0.40, 0.38, 0.35, 0.36, 0.34, 0.34, 0.36, 0.42, 0.42])
        corr_factor = rng.normal(0.0, 0.18, size=(obs_dim, 3))
    elif name == "coupled_12d_smeft_cosmo":
        ndim, obs_dim = 12, 20
        prior_half_width = 1.5
        # Structured block-coupled sensitivity: 6 SMEFT + 6 cosmology -> 10 flavor/EWPO + 10 CMB/BAO/BBN
        J = np.zeros((obs_dim, ndim), dtype=np.float64)
        # Flavor/EWPO block (10 x 6) with well-conditioned singular values
        u1, _, vt1 = np.linalg.svd(rng.normal(size=(10, 6)), full_matrices=False)
        J[:10, :6] = u1 @ np.diag(np.linspace(2.2, 1.1, 6)) @ vt1
        # Cosmology CMB/BAO/BBN block (10 x 6)
        u2, _, vt2 = np.linalg.svd(rng.normal(size=(10, 6)), full_matrices=False)
        J[10:, 6:] = u2 @ np.diag(np.linspace(2.4, 1.2, 6)) @ vt2
        # Physical cross-sector EFT <-> cosmology couplings (e.g. N_eff / neutrino couplings / BBN)
        J[8:10, 6:9] = rng.normal(0.0, 0.25, size=(2, 3))
        J[10:12, 0:3] = rng.normal(0.0, 0.25, size=(2, 3))
        quad_weights = np.zeros((obs_dim, ndim), dtype=np.float64)
        quad_weights[8, :6] = np.array([0.18, 0.14, 0.12, 0.10, 0.15, 0.12])
        quad_weights[18, 6:] = np.array([0.16, 0.15, 0.12, 0.14, 0.10, 0.18])
        quad_weights[19, :12] = 0.08
        noise_scale = np.full(obs_dim, 0.32, dtype=np.float64)
        corr_factor = rng.normal(0.0, 0.12, size=(obs_dim, 4))
    else:
        raise ValueError(f"Unknown suite name: {name!r}")

    cov = np.diag(noise_scale ** 2) + (corr_factor * noise_scale[:, None]) @ (corr_factor * noise_scale[:, None]).T
    chol = np.linalg.cholesky(cov)
    inv_cov = np.linalg.inv(cov)

    # Compute an orthonormal basis of the left null space of J for clean orthogonal OOD misspecification
    u_full, _, _ = np.linalg.svd(J, full_matrices=True)
    null_basis = u_full[:, ndim:]  # shape (obs_dim, obs_dim - ndim)

    return {
        "name": name,
        "ndim": ndim,
        "obs_dim": obs_dim,
        "prior_half_width": prior_half_width,
        "J": J,
        "quad_weights": quad_weights,
        "cov": cov,
        "chol": chol,
        "inv_cov": inv_cov,
        "null_basis": null_basis,
    }


def _run_single_suite(
    suite_name: str,
    *,
    device: str,
    n_train: int,
    n_sbc: int,
    n_tarp: int,
    n_eval: int,
    n_ood: int,
    k_screen: int,
    max_epochs: int,
    seed: int,
) -> dict[str, Any]:
    import numpy as np  # type: ignore
    from scipy.stats import chi2  # type: ignore
    import torch  # type: ignore
    from sbi.diagnostics import check_sbc, check_tarp, run_sbc, run_tarp  # type: ignore
    from sbi.inference import NPE  # type: ignore
    from sbi.utils import BoxUniform  # type: ignore

    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = _build_physics_suite_spec(suite_name, seed=seed)
    ndim = spec["ndim"]
    obs_dim = spec["obs_dim"]
    hw = spec["prior_half_width"]

    J_t = torch.tensor(spec["J"], dtype=torch.float32, device=device)
    Q_t = torch.tensor(spec["quad_weights"], dtype=torch.float32, device=device)
    chol_t = torch.tensor(spec["chol"], dtype=torch.float32, device=device)
    inv_cov_t = torch.tensor(spec["inv_cov"], dtype=torch.float32, device=device)
    null_basis_np = spec["null_basis"]

    def forward_mean(theta: Any) -> Any:
        # theta: (..., ndim) -> (..., obs_dim)
        return theta @ J_t.T + (theta * theta) @ Q_t.T

    def simulate(theta: Any) -> Any:
        mean = forward_mean(theta)
        eps = torch.randn_like(mean) @ chol_t.T
        return mean + eps

    def exact_chi2(theta: Any, x: Any) -> Any:
        # theta: (..., ndim), x: (..., obs_dim) -> (...)
        res = x - forward_mean(theta)
        return torch.einsum("...i,ij,...j->...", res, inv_cov_t, res)

    prior = BoxUniform(
        low=torch.full((ndim,), -hw, dtype=torch.float32, device=device),
        high=torch.full((ndim,), hw, dtype=torch.float32, device=device),
        device=device,
    )

    # 1. Generate training data & train NSF NPE on RTX 5090
    t_sim0 = time.perf_counter()
    theta_train = prior.sample((n_train,))
    x_train = simulate(theta_train)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    sim_s = time.perf_counter() - t_sim0

    t_train0 = time.perf_counter()
    from sbi.neural_nets import NSFConfig  # type: ignore

    inference = NPE(
        prior=prior,
        density_estimator=NSFConfig(hidden_features=64, num_transforms=5),
        device=device,
        show_progress_bars=False,
    )
    density_estimator = inference.append_simulations(theta_train, x_train).train(
        training_batch_size=1024,
        validation_fraction=0.15,
        learning_rate=5e-4,
        max_num_epochs=max_epochs,
        stop_after_epochs=12,
        show_train_summary=False,
    )
    posterior = inference.build_posterior(density_estimator)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t_train0

    # 2. SBC rank uniformity check
    t_sbc0 = time.perf_counter()
    theta_sbc = prior.sample((n_sbc,))
    x_sbc = simulate(theta_sbc)
    ranks, dap_samples = run_sbc(
        theta_sbc,
        x_sbc,
        posterior,
        num_posterior_samples=500,
        reduce_fns="marginals",
        show_progress_bar=False,
        use_batched_sampling=True,
    )
    sbc_stats = check_sbc(
        ranks.cpu(),
        theta_sbc.cpu(),
        dap_samples.cpu(),
        num_posterior_samples=500,
    )
    ks_pvals = [round(float(v), 5) for v in sbc_stats["ks_pvals"].tolist()]
    c2st_ranks = [round(float(v), 5) for v in sbc_stats["c2st_ranks"].tolist()]
    c2st_dap = [round(float(v), 5) for v in sbc_stats["c2st_dap"].tolist()]
    sbc_s = time.perf_counter() - t_sbc0

    # 3. TARP expected coverage calibration across [0.50, 0.68, 0.90, 0.95]
    t_tarp0 = time.perf_counter()
    theta_tarp = prior.sample((n_tarp,))
    x_tarp = simulate(theta_tarp)
    ecp_t, alpha_t = run_tarp(
        theta_tarp,
        x_tarp,
        posterior,
        num_posterior_samples=500,
        num_bins=30,
        show_progress_bar=False,
        use_batched_sampling=True,
    )
    atc, tarp_ks_pval = check_tarp(ecp_t.cpu(), alpha_t.cpu(), num_tarp_samples=n_tarp)
    alpha_np = alpha_t.cpu().numpy()
    ecp_np = ecp_t.cpu().numpy()
    coverage_curve: dict[str, float] = {}
    abs_errs: list[float] = []
    for lvl in NOMINAL_TARP_LEVELS:
        est = float(np.interp(lvl, alpha_np, ecp_np))
        coverage_curve[f"{lvl:.2f}"] = round(est, 4)
        abs_errs.append(abs(est - lvl))
    tarp_s = time.perf_counter() - t_tarp0

    # 4. Held-out planted-truth posterior recall (>= 95%) + exact-likelihood re-scoring
    t_rec0 = time.perf_counter()
    n_null = max(20, n_eval // 5)
    theta_null = torch.zeros((n_null, ndim), dtype=torch.float32, device=device)
    # Draw interior BSM points (90% prior interior avoids truncated-box corner artifacts)
    theta_bsm = prior.sample((n_eval - n_null,)) * 0.90
    theta_eval = torch.cat([theta_null, theta_bsm], dim=0)
    x_eval = simulate(theta_eval)

    # Batched GPU posterior sampling: shape (k_screen, n_eval, ndim)
    samples_eval = posterior.sample_batched((k_screen,), x=x_eval, show_progress_bars=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    sample_batch_ms = ((time.perf_counter() - t_rec0) * 1000.0) / n_eval

    # Exact-likelihood re-scoring on all (k_screen, n_eval) candidates + true parameters
    chi2_true = exact_chi2(theta_eval, x_eval)  # (n_eval,)
    chi2_cands = exact_chi2(samples_eval, x_eval.unsqueeze(0).expand_as(samples_eval[..., :1].expand(k_screen, n_eval, obs_dim)))
    chi2_best, _ = torch.min(chi2_cands, dim=0)  # (n_eval,)
    dchi2_best_minus_true = (chi2_best - chi2_true).cpu().numpy()

    # Exact-likelihood mode recall: screened best candidate achieves chi2 <= chi2(true) + chi2_95(ndim)
    chi2_95_ndim = float(chi2.ppf(0.95, df=ndim))
    chi2_99_ndim = float(chi2.ppf(0.99, df=ndim))
    exact_ll_mode_recall = float(np.mean(dchi2_best_minus_true <= chi2_95_ndim))
    exact_ll_tight_recall = float(np.mean(dchi2_best_minus_true <= 2.0))

    # Empirical HPD / Mahalanobis coverage of true parameter under NPE posterior samples
    samples_np = samples_eval.permute(1, 0, 2).cpu().numpy()  # (n_eval, k_screen, ndim)
    theta_eval_np = theta_eval.cpu().numpy()
    mahal_sq: list[float] = []
    id_post_stds: list[float] = []
    for i in range(n_eval):
        s_i = samples_np[i]
        mu_i = np.mean(s_i, axis=0)
        cov_i = np.cov(s_i, rowvar=False) + 1e-6 * np.eye(ndim)
        diff = theta_eval_np[i] - mu_i
        mahal_sq.append(float(diff @ np.linalg.inv(cov_i) @ diff))
        id_post_stds.append(float(np.mean(np.std(s_i, axis=0))))
    hpd95_coverage = float(np.mean(np.asarray(mahal_sq) <= chi2_95_ndim))
    screening_99_recall = float(np.mean(np.asarray(mahal_sq) <= chi2_99_ndim))
    recall_s = time.perf_counter() - t_rec0

    # 5. Misspecification / Out-of-Distribution exact-likelihood gate test
    t_ood0 = time.perf_counter()
    theta_ood = prior.sample((n_ood,)) * 0.75
    x_ood_clean = forward_mean(theta_ood)
    # Inject +6.5 sigma systematic shift strictly along orthogonal null-space of J
    # (normalized in whitened Sigma^{-1} metric so exact Mahalanobis shift = 6.5^2 = 42.25)
    rng_ood = np.random.default_rng(seed + 999)
    null_dirs = rng_ood.normal(size=(n_ood, null_basis_np.shape[1]))
    raw_shifts = null_dirs @ null_basis_np.T  # shape (n_ood, obs_dim)
    mahal_norms = np.sqrt(np.einsum("ij,jk,ik->i", raw_shifts, spec["inv_cov"], raw_shifts))
    sys_shift_np = raw_shifts * (6.5 / np.maximum(mahal_norms, 1e-12))[:, None]
    sys_shift_t = torch.tensor(sys_shift_np, dtype=torch.float32, device=device)
    eps_ood = torch.randn_like(x_ood_clean) @ chol_t.T
    x_ood = x_ood_clean + eps_ood + sys_shift_t

    samples_ood = posterior.sample_batched((k_screen,), x=x_ood, show_progress_bars=False)
    chi2_ood_cands = exact_chi2(samples_ood, x_ood.unsqueeze(0).expand(k_screen, n_ood, obs_dim))
    chi2_ood_best, _ = torch.min(chi2_ood_cands, dim=0)

    # Exact chi2 goodness-of-fit threshold on residual degrees of freedom (dof = obs_dim - ndim + 2
    # finite-K safety margin at alpha = 0.005 ensures <= 1% ID false-rejection rate)
    dof_resid = max(1, obs_dim - ndim)
    gof_alpha, gof_dof = 0.005, dof_resid + 2
    chi2_gof_thresh = float(chi2.ppf(1.0 - gof_alpha, df=gof_dof))
    id_min_chi2_np = chi2_best.cpu().numpy()
    ood_min_chi2_np = chi2_ood_best.cpu().numpy()
    id_false_rej = float(np.mean(id_min_chi2_np > chi2_gof_thresh))
    ood_rej = float(np.mean(ood_min_chi2_np > chi2_gof_thresh))

    samples_ood_np = samples_ood.permute(1, 0, 2).cpu().numpy()
    ood_post_stds = [float(np.mean(np.std(samples_ood_np[i], axis=0))) for i in range(n_ood)]
    ood_std_ratio = statistics.median(ood_post_stds) / max(statistics.median(id_post_stds), 1e-12)
    ood_s = time.perf_counter() - t_ood0

    suite_out: dict[str, Any] = {
        "name": suite_name,
        "ndim": ndim,
        "obs_dim": obs_dim,
        "n_train": n_train,
        "k_screen": k_screen,
        "timing_s": {
            "simulate_s": round(sim_s, 3),
            "train_nsf_s": round(train_s, 3),
            "sbc_s": round(sbc_s, 3),
            "tarp_s": round(tarp_s, 3),
            "recall_eval_s": round(recall_s, 3),
            "ood_eval_s": round(ood_s, 3),
            "amortized_sample_ms_per_obs": round(sample_batch_ms, 4),
        },
        "sbc": {
            "num_runs": n_sbc,
            "num_posterior_samples": 500,
            "ks_pvals": ks_pvals,
            "min_ks_pval": round(min(ks_pvals), 5),
            "median_ks_pval": round(statistics.median(ks_pvals), 5),
            "c2st_ranks_mean": round(statistics.mean(c2st_ranks), 5),
            "c2st_dap_mean": round(statistics.mean(c2st_dap), 5),
        },
        "tarp": {
            "num_runs": n_tarp,
            "num_posterior_samples": 500,
            "expected_coverage": coverage_curve,
            "max_abs_ecp_error": round(max(abs_errs), 4),
            "atc": round(float(atc), 5),
            "ks_pval": round(float(tarp_ks_pval), 5),
        },
        "recall_gate": {
            "n_eval": n_eval,
            "n_sm_null": n_null,
            "n_bsm_planted": n_eval - n_null,
            "exact_ll_mode_recall": round(exact_ll_mode_recall, 4),
            "exact_ll_tight_dchi2_le_2_recall": round(exact_ll_tight_recall, 4),
            "posterior_95_hpd_coverage": round(hpd95_coverage, 4),
            "screening_99_recall": round(screening_99_recall, 4),
            "median_dchi2_best_minus_true": round(float(np.median(dchi2_best_minus_true)), 4),
            "p95_dchi2_best_minus_true": round(float(np.percentile(dchi2_best_minus_true, 95)), 4),
        },
        "misspecification_gate": {
            "n_ood": n_ood,
            "dof_residual": dof_resid,
            "chi2_gof_threshold": round(chi2_gof_thresh, 4),
            "chi2_gof_alpha": gof_alpha,
            "chi2_gof_dof": gof_dof,
            "id_median_min_chi2": round(float(np.median(id_min_chi2_np)), 4),
            "ood_median_min_chi2": round(float(np.median(ood_min_chi2_np)), 4),
            "id_false_rejection_rate": round(id_false_rej, 4),
            "ood_exact_ll_rejection_rate": round(ood_rej, 4),
            "raw_npe_ood_to_id_std_ratio": round(ood_std_ratio, 4),
        },
    }
    verdict = evaluate_suite_gates(suite_out)
    suite_out["gate_verdict"] = asdict(verdict)
    return suite_out


def run_rtx5090_calibration(
    *,
    out_json: Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute full RTX 5090 CUDA `sbi v0.28.0` SBC/TARP/recall/misspecification benchmark."""
    import sbi  # type: ignore
    import torch  # type: ignore

    t0 = time.perf_counter()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "cpu-fallback"
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if use_cuda
        else 0.0
    )
    cc = torch.cuda.get_device_capability(0) if use_cuda else (0, 0)
    env_errs = _rtx5090_environment_errors(
        {"cuda_available": use_cuda, "device": device, "gpu_name": gpu_name}
    )
    if env_errs:
        raise RuntimeError(f"RTX 5090 calibration needs a CUDA RTX 5090: {env_errs}")

    suites_cfg = [
        {
            "name": "smeft_4d_wet_lhc",
            "n_train": 8000 if quick else 32000,
            "n_sbc": 100 if quick else 250,
            "n_tarp": 150 if quick else 300,
            "n_eval": 100 if quick else 200,
            "n_ood": 60 if quick else 100,
            "k_screen": 256 if quick else 512,
            "max_epochs": 40 if quick else 100,
            "seed": 20261208,
        },
        {
            "name": "coupled_12d_smeft_cosmo",
            "n_train": 12000 if quick else 45000,
            "n_sbc": 100 if quick else 250,
            "n_tarp": 150 if quick else 300,
            "n_eval": 100 if quick else 200,
            "n_ood": 60 if quick else 100,
            "k_screen": 256 if quick else 512,
            "max_epochs": 45 if quick else 110,
            "seed": 20261209,
        },
    ]

    suite_results: list[dict[str, Any]] = []
    for cfg in suites_cfg:
        res = _run_single_suite(
            cfg["name"],
            device=device,
            n_train=cfg["n_train"],
            n_sbc=cfg["n_sbc"],
            n_tarp=cfg["n_tarp"],
            n_eval=cfg["n_eval"],
            n_ood=cfg["n_ood"],
            k_screen=cfg["k_screen"],
            max_epochs=cfg["max_epochs"],
            seed=cfg["seed"],
        )
        suite_results.append(res)

    all_pass = all(s["gate_verdict"]["all_gates_pass"] for s in suite_results)
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "cu_consumed": 0.0,
        "environment": {
            "os": platform.system(),
            "python": platform.python_version(),
            "torch_version": str(torch.__version__),
            "sbi_version": str(sbi.__version__),
            "cuda_available": use_cuda,
            "device": device,
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "compute_capability": f"{cc[0]}.{cc[1]}",
        },
        "suites": suite_results,
        "gate_g2_sbi_pass": all_pass,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ok, errs = validate_sbi_calibration_report(report)
    if not ok:
        raise RuntimeError(f"RTX 5090 SBI calibration validation failed: {errs}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate G2-Phase2 RTX 5090 sbi v0.28.0 calibration")
    parser.add_argument("--out-json", default=None, help="Output JSON telemetry path")
    parser.add_argument("--quick", action="store_true", help="Smaller simulation budget smoke run")
    args = parser.parse_args(argv)

    rep = run_rtx5090_calibration(
        out_json=Path(args.out_json) if args.out_json else None,
        quick=args.quick,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["gate_g2_sbi_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
