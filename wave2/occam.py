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
from typing import Any, Callable, Mapping, Sequence

from guards.saturation import evaluate_wave2_saturation


def _require_strict_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool/float), got {type(value).__name__}: {value!r}")
    return value


def elias_gamma_bits(n: int) -> int:
    """Exact prefix-free Elias gamma codelength in bits for positive integers n >= 1.

    Satisfies Kraft's equality: sum_{n >= 1} 2^{-elias_gamma_bits(n)} = 1 <= 1.
    """
    val = _require_strict_int(n, name="n")
    if val < 1:
        raise ValueError(f"elias_gamma_bits requires integer n >= 1, got {n!r}")
    return 2 * (val.bit_length() - 1) + 1


def prefix_free_bdag_code_bits(
    *,
    ast_tokens: Sequence[int] | None = None,
    vocab_size: int | None = None,
    bdag_bytes: bytes | None = None,
) -> float:
    """Self-delimiting prefix-free codelength in bits for a `.bdag` byte blob or AST token stream.

    Uses an Elias-gamma length header `L_gamma(|x| + 1)` followed by fixed-width payload bits:
      - `bdag_bytes`: `elias_gamma_bits(len(bdag_bytes) + 1) + 8 * len(bdag_bytes)` bits
        (Kraft sum over all finite byte strings = sum_{L >= 0} 256^L * 2^{-(L_gamma(L+1) + 8L)} = 1).
      - `ast_tokens`: requires explicit fixed `vocab_size >= 2` (preventing data-dependent
        vocabulary divergence); `elias_gamma_bits(len(ast_tokens) + 1) + len(ast_tokens) * log2(vocab_size)`
        bits (Kraft sum over all finite token streams over `vocab_size >= 2` = 1).
    """
    if bdag_bytes is not None and ast_tokens is not None:
        raise ValueError("Provide at most one of `bdag_bytes` or `ast_tokens`, not both.")
    if bdag_bytes is not None:
        if not isinstance(bdag_bytes, (bytes, bytearray)):
            raise TypeError(f"bdag_bytes must be bytes or bytearray, got {type(bdag_bytes).__name__}")
        n_bytes = len(bdag_bytes)
        return float(elias_gamma_bits(n_bytes + 1) + 8 * n_bytes)
    if ast_tokens is not None:
        if isinstance(ast_tokens, (str, bytes, bytearray)):
            raise TypeError(f"ast_tokens must be a sequence of ints, not {type(ast_tokens).__name__}")
        if vocab_size is None:
            raise ValueError(
                "Explicit fixed vocab_size >= 2 is required for Kraft-valid AST prefix coding; "
                "data-inferred vocab_size violates Kraft's inequality."
            )
        v = _require_strict_int(vocab_size, name="vocab_size")
        if v < 2:
            raise ValueError(f"vocab_size must be >= 2 for prefix-free AST coding, got {v}")
        tokens = [_require_strict_int(t, name="ast_token") for t in ast_tokens]
        if any(t < 0 for t in tokens):
            raise ValueError("ast_tokens entries must be non-negative token IDs")
        if any(t >= v for t in tokens):
            raise ValueError(f"ast_tokens contains token ID >= vocab_size ({v})")
        return float(elias_gamma_bits(len(tokens) + 1)) + float(len(tokens)) * math.log2(float(v))
    raise ValueError("Either `bdag_bytes` or `ast_tokens` must be supplied.")


def exact_discrete_codebook_entropy_bits(
    symbol_counts: Mapping[Any, int] | Sequence[int],
) -> tuple[float, float, int]:
    """Compute exact discrete empirical codebook entropy `N * H_b(p) = sum c_i (-log2(c_i / N))`.

    Returns `(total_bits, hb_bits_per_symbol, total_count)`.
    Note: `N * H_b(p_hat)` alone is an empirical lower bound (not Kraft-valid without a
    type-class / histogram hyperprior header `L^Psi`); see `kraft_valid_codebook_code_bits`.
    """
    if isinstance(symbol_counts, (str, bytes, bytearray)):
        raise TypeError(f"symbol_counts must be a mapping or int sequence, not {type(symbol_counts).__name__}")
    raw_counts = list(symbol_counts.values()) if isinstance(symbol_counts, Mapping) else list(symbol_counts)
    counts = [_require_strict_int(c, name="symbol_count") for c in raw_counts]
    if any(c < 0 for c in counts):
        raise ValueError("symbol_counts must be non-negative integers")
    total = sum(counts)
    if total == 0:
        return 0.0, 0.0, 0
    total_f = float(total)
    total_bits = 0.0
    for c in counts:
        if c > 0:
            p = float(c) / total_f
            total_bits += float(c) * (-math.log2(p))
    return total_bits, total_bits / total_f, total


def kraft_valid_codebook_code_bits(
    symbol_counts: Mapping[Any, int] | Sequence[int],
) -> tuple[float, float, float, float, int]:
    """Exact Kraft-valid two-part discrete codebook codelength in bits (`N * H_b(p) + L^Psi`).

    Adds the exact self-delimiting type-class hyperprior header:
      `L^Psi = elias_gamma_bits(M) + elias_gamma_bits(N + 1) + log2(comb(N + M - 1, M - 1))`
    so that over all finite alphabets `M >= 1`, lengths `N >= 0`, and sequences `x in [M]^N`,
    `sum_{M, N, x} 2^{-(N * H_b(p_hat(x)) + L^Psi(M, N))} <= 1`.
    Returns `(total_kraft_bits, empirical_entropy_bits, typeclass_header_bits, hb_bits, total_count)`.
    """
    emp_bits, hb_bits, total = exact_discrete_codebook_entropy_bits(symbol_counts)
    raw_counts = list(symbol_counts.values()) if isinstance(symbol_counts, Mapping) else list(symbol_counts)
    m = len(raw_counts)
    if m == 0:
        return 0.0, 0.0, 0.0, 0.0, 0
    header_bits = float(elias_gamma_bits(m) + elias_gamma_bits(total + 1)) + math.log2(
        float(math.comb(total + m - 1, m - 1))
    )
    return emp_bits + header_bits, emp_bits, header_bits, hb_bits, total


def verify_kraft_sum(code_lengths_bits: Sequence[float], *, tol: float = 1e-12) -> tuple[bool, float]:
    """Check Kraft's inequality `sum_i 2^{-L_i} <= 1` for a finite list of bit codelengths."""
    kraft_sum = 0.0
    for length in code_lengths_bits:
        val = float(length)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Code length must be finite and non-negative, got {length!r}")
        kraft_sum += 2.0 ** (-val)
    return kraft_sum <= 1.0 + tol, kraft_sum


def compute_clean_room_mdl(
    *,
    max_log_likelihood: float,
    n_free_params: int,
    n_observations: int,
    operator_grammar_depth: int = 0,
    fisher_diag_eigenvalues: Sequence[float] | Any | None = None,
    prefix_code_bits: float | None = None,
    ast_tokens: Sequence[int] | None = None,
    ast_vocab_size: int | None = None,
    bdag_bytes: bytes | None = None,
    codebook_counts: Mapping[Any, int] | Sequence[int] | None = None,
    require_kraft_valid: bool = False,
    null_log_likelihood: float | None = None,
    log_marginal_evidence: float | None = None,
) -> dict[str, Any]:
    """Clean-room MIT MDL score (Rissanen two-part / Kraft-valid prefix `.bdag` + codebook MDL in nats).

    Zero code derived from `DeaglanBartlett/ESR`.
      - Class-C heuristic BIC score (`log_marginal_evidence is None` and `k > 0`):
        `L_total = -log L_max + (k/2) * log(N) + grammar_nats + codebook_total_nats + fisher_nats`.
        Because asymptotic BIC around a post-hoc MLE can violate `E_0[exp(null_nll - L)] <= 1`,
        `savi_evalue_eligible` is strictly `False` whenever `k > 0` without `log_marginal_evidence`.
      - Exact Kraft-valid SAVI-eligible mode (`k == 0` fixed point hypothesis OR explicit finite
        proper Bayesian `log_marginal_evidence` + verified `bdag_bytes`/`ast_tokens` prefix code
        + exact type-class hyperprior header `L^Psi` when `codebook_counts` is given):
        `L_total = (-log_marginal_evidence if supplied else -log L_max) + grammar_nats + codebook_total_nats`.
    """
    n_obs = _require_strict_int(n_observations, name="n_observations")
    if n_obs < 1:
        raise ValueError(f"n_observations must be >= 1, got {n_obs}")
    k = _require_strict_int(n_free_params, name="n_free_params")
    if k < 0:
        raise ValueError(f"n_free_params must be >= 0, got {k}")
    depth = _require_strict_int(operator_grammar_depth, name="operator_grammar_depth")
    if depth < 0:
        raise ValueError(f"operator_grammar_depth must be >= 0, got {depth}")
    max_ll = float(max_log_likelihood)
    if not math.isfinite(max_ll):
        raise ValueError(f"max_log_likelihood must be finite, got {max_log_likelihood!r}")
    if null_log_likelihood is not None:
        null_ll = float(null_log_likelihood)
        if not math.isfinite(null_ll):
            raise ValueError(f"null_log_likelihood must be finite, got {null_log_likelihood!r}")
    else:
        null_ll = None
    if log_marginal_evidence is not None:
        log_z = float(log_marginal_evidence)
        if not math.isfinite(log_z):
            raise ValueError(f"log_marginal_evidence must be finite, got {log_marginal_evidence!r}")
    else:
        log_z = None

    supplied_sources = sum(x is not None for x in (prefix_code_bits, bdag_bytes, ast_tokens))
    if supplied_sources > 1:
        raise ValueError(
            "Provide at most one of `prefix_code_bits`, `bdag_bytes`, or `ast_tokens`."
        )

    if bdag_bytes is not None or ast_tokens is not None:
        grammar_bits = prefix_free_bdag_code_bits(
            ast_tokens=ast_tokens,
            vocab_size=ast_vocab_size,
            bdag_bytes=bdag_bytes,
        )
        grammar_encoding = "prefix_free_bdag" if bdag_bytes is not None else "prefix_free_ast"
        grammar_kraft_valid = True
    elif prefix_code_bits is not None:
        bits_val = float(prefix_code_bits)
        if not math.isfinite(bits_val) or bits_val < 0.0:
            raise ValueError(f"prefix_code_bits must be finite and >= 0, got {prefix_code_bits!r}")
        if require_kraft_valid:
            raise ValueError(
                "Unverified raw prefix_code_bits rejected under require_kraft_valid=True; "
                "supply self-delimiting bdag_bytes or ast_tokens with explicit fixed ast_vocab_size."
            )
        grammar_bits = bits_val
        grammar_encoding = "explicit_unverified_bits"
        grammar_kraft_valid = False
    else:
        if require_kraft_valid:
            raise ValueError(
                "Non-Kraft operator_grammar_depth fallback rejected under require_kraft_valid=True; "
                "supply bdag_bytes or ast_tokens with explicit fixed ast_vocab_size."
            )
        grammar_bits = float(depth)
        grammar_encoding = "legacy_non_kraft_depth_fallback"
        grammar_kraft_valid = False

    grammar_nats = grammar_bits * math.log(2.0)

    codebook_total_bits = 0.0
    codebook_entropy_bits = 0.0
    codebook_header_bits = 0.0
    codebook_hb_bits = 0.0
    codebook_n_symbols = 0
    if codebook_counts is not None:
        (
            codebook_total_bits,
            codebook_entropy_bits,
            codebook_header_bits,
            codebook_hb_bits,
            codebook_n_symbols,
        ) = kraft_valid_codebook_code_bits(codebook_counts)
    codebook_entropy_nats = codebook_entropy_bits * math.log(2.0)
    codebook_total_nats = codebook_total_bits * math.log(2.0)

    fisher_nats = 0.0
    if fisher_diag_eigenvalues is not None and len(fisher_diag_eigenvalues) > 0:
        for raw_eig in fisher_diag_eigenvalues:
            eig = float(raw_eig)
            if not math.isfinite(eig) or eig < 0.0:
                raise ValueError(f"Fisher diagonal eigenvalue must be finite and >= 0, got {raw_eig!r}")
            fisher_nats += 0.5 * math.log(max(1.0, eig))

    n_eff = max(2, n_obs)
    data_nll = -max_ll
    param_bic_term = 0.5 * k * math.log(n_eff) if log_z is None else 0.0
    likelihood_nats = -log_z if log_z is not None else (data_nll + param_bic_term + fisher_nats)
    total_nats = likelihood_nats + grammar_nats + codebook_total_nats
    savi_evalue_eligible = grammar_kraft_valid and (k == 0 or log_z is not None)

    result: dict[str, Any] = {
        "trust_tier": "class_c_empirical_unverified_by_kernel",
        "mdl_total_nats": round(total_nats, 5),
        "data_nll_nats": round(data_nll, 5),
        "param_bic_nats": round(param_bic_term, 5),
        "log_marginal_evidence_nats": round(log_z, 5) if log_z is not None else None,
        "grammar_nats": round(grammar_nats, 5),
        "grammar_bits": round(grammar_bits, 5),
        "grammar_encoding": grammar_encoding,
        "kraft_valid": grammar_kraft_valid,
        "savi_evalue_eligible": savi_evalue_eligible,
        "codebook_entropy_bits": round(codebook_entropy_bits, 5),
        "codebook_entropy_nats": round(codebook_entropy_nats, 5),
        "codebook_typeclass_header_bits": round(codebook_header_bits, 5),
        "codebook_total_bits": round(codebook_total_bits, 5),
        "codebook_total_nats": round(codebook_total_nats, 5),
        "codebook_hb_bits": round(codebook_hb_bits, 5),
        "codebook_n_symbols": codebook_n_symbols,
        "fisher_precision_nats": round(fisher_nats, 5),
    }
    if null_ll is not None:
        null_nll_nats = -null_ll
        log2_e = (null_nll_nats - total_nats) / math.log(2.0)
        result["savi_log2_evalue_bound"] = round(log2_e, 5) if savi_evalue_eligible else None
    return result


def run_nautilus_evidence(
    loglike_batch: Callable[[Any], Any],
    *,
    ndim: int,
    prior_half_width: float,
    n_live: int = 400,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Run vectorized `nautilus-sampler v1.0.6` (MIT) + `anesthetic v2.16.0` (MIT) diagnostics."""
    import numpy as np  # type: ignore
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
    loglike_scalar: Callable[[Any], float],
    *,
    ndim: int,
    prior_half_width: float,
    nlive: int = 250,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Run independent `dynesty v3.2.0` (MIT) nested sampler for K2 cross-check."""
    import dynesty  # type: ignore
    import numpy as np  # type: ignore

    rng = np.random.default_rng(seed)

    def ptform(u: Any) -> Any:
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
    loglike_batch: Callable[[Any], Any],
    loglike_scalar: Callable[[Any], float],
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

    # 3. Profile dChi2 & clean-room MIT Kraft-valid MDL (using Bayesian log_z + fixed global vocab)
    profile_dchi2 = 2.0 * (naut_1x["max_log_l"] - sm_log_l)
    fixed_ast_vocab = 64
    if ndim < 0 or ndim >= fixed_ast_vocab:
        raise ValueError(f"ndim={ndim} out of range for fixed global AST vocab {fixed_ast_vocab}")
    mdl_sm = compute_clean_room_mdl(
        max_log_likelihood=sm_log_l,
        n_free_params=0,
        n_observations=n_observations,
        operator_grammar_depth=0,
        ast_tokens=[],
        ast_vocab_size=fixed_ast_vocab,
        require_kraft_valid=True,
        null_log_likelihood=sm_log_l,
    )
    mdl_bsm = compute_clean_room_mdl(
        max_log_likelihood=naut_1x["max_log_l"],
        n_free_params=ndim,
        n_observations=n_observations,
        operator_grammar_depth=ndim,
        ast_tokens=list(range(ndim)),
        ast_vocab_size=fixed_ast_vocab,
        require_kraft_valid=True,
        null_log_likelihood=sm_log_l,
        log_marginal_evidence=float(naut_1x["log_z"]),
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
