#!/usr/bin/env python3
"""Batched IEEE-754 FP64 semidefinite solver and certificate search (stdlib core + optional [gpu]).

Pure Python >= 3.10 standard library at import time (`KERNEL_AUTHORITY == 0`, zero third-party
dependencies required). When optional `[gpu]` (`torch>=2.2`) is installed, solves batches of
`control/lifted_sdp.py` `MatrixProgram`s in strict IEEE-754 `float64` (TF32 disabled, CUDA
execution strictly locked to A100/H100 GPUs) using symmetric packed (`svec`) Schur complements.

Floating-point multipliers are never trusted: every candidate solution is rounded to exact
integers via the same residual Cholesky + diagonal-dominance decomposition as
`control/lifted_search.py` and verified by `control/lifted_certificate.py::check` before
`Lifted.safe_of_check` acts as the sole kernel judge.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from control.lifted_certificate import (
    Certificate,
    Fact,
    Form,
    LiftedSystem,
    Proof,
    Row,
    Step,
    Term,
    above,
    apply_step,
    below,
    check,
    check_proof,
    circuit_facts,
    form_matrix,
    form_parts,
    main_target,
    proof_form,
    sym,
    unit,
)
from control.lifted_sdp import MatrixProgram, Solution, cholesky, dot, solve as solve_stdlib
from control.lifted_search import (
    Region,
    SearchFailure,
    _round_down,
    _round_up,
    _with_multiplier,
    candidate_form,
    coordinates,
    index,
    products,
)

KERNEL_AUTHORITY = 0

# Strict FP64 CUDA allowlist/banlist (64-bit GPU runs strictly on A100 and H100 only).
FP64_ALLOWED_GPU_SUBSTRINGS: Tuple[str, ...] = ("a100", "h100")
FP64_BANNED_GPU_SUBSTRINGS: Tuple[str, ...] = ("t4", "l4", "g4", "rtx", "tpu", "v100", "p100", "k80")
DEFAULT_MAX_BATCH_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB working-set cap per GPU chunk


class Fp64HardwareViolationError(ValueError):
    """Fail-closed guard: CUDA FP64 SDP solving is permitted strictly on A100/H100 GPUs."""


def assert_fp64_gpu_allowed(device_name: str) -> None:
    """Fail closed unless a CUDA device name is an allowlisted FP64 GPU (A100 or H100)."""
    clean = str(device_name or "").strip()
    low = clean.lower()
    if not low:
        raise Fp64HardwareViolationError("Empty CUDA device name; FP64 SDP search requires A100 or H100.")
    for banned in FP64_BANNED_GPU_SUBSTRINGS:
        if banned in low:
            raise Fp64HardwareViolationError(
                f"CUDA device {clean!r} is banned for FP64 SDP search (matched {banned!r}); "
                "64-bit runs require A100 or H100 only."
            )
    if not any(ok in low for ok in FP64_ALLOWED_GPU_SUBSTRINGS):
        raise Fp64HardwareViolationError(
            f"CUDA device {clean!r} is not on the FP64 allowlist {FP64_ALLOWED_GPU_SUBSTRINGS}."
        )


def assert_fp64_dtype(dtype_name: str) -> None:
    """Fail closed unless tensor precision is strictly 64-bit IEEE-754 float64."""
    low = str(dtype_name or "").strip().lower()
    if low not in ("float64", "torch.float64", "fp64", "double"):
        raise Fp64HardwareViolationError(
            f"Precision {dtype_name!r} is forbidden for lifted SDP solving; strictly float64 required."
        )


def _rank2_frobenius_norm(vectors: Sequence[Sequence[float]], terms: Sequence[Tuple[float, int, int]]) -> float:
    """Exact Frobenius norm of sum_a (c_a / 2) * (v_{p_a} v_{q_a}^T + v_{q_a} v_{p_a}^T) in O(r^2 * n)."""
    r = len(terms)
    if r == 0:
        return 0.0
    if r == 1:
        c, p, q = terms[0]
        u, v = vectors[p], vectors[q]
        if p == q:
            return abs(c) * dot(u, u)
        uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
        return abs(c) * math.sqrt(max(0.0, 0.5 * (uu * vv + uv * uv)))
    total = 0.0
    for a in range(r):
        ca, pa, qa = terms[a]
        ua, va = vectors[pa], vectors[qa]
        for b in range(a, r):
            cb, pb, qb = terms[b]
            ub, vb = vectors[pb], vectors[qb]
            contrib = 0.5 * ca * cb * (dot(ua, ub) * dot(va, vb) + dot(ua, vb) * dot(va, ub))
            total += contrib if a == b else 2.0 * contrib
    return math.sqrt(max(0.0, total))


def build_matrix_program_fast(
    system: LiftedSystem,
    region: Region,
    target: Form,
    facts: Sequence[Fact],
    terms: Sequence[Term],
    coords: Sequence[int],
) -> Tuple[MatrixProgram, float]:
    """Build the exact same `MatrixProgram` as `ProofSearch._program`, using O(r^2 n) fact norms."""
    at = {c: i for i, c in enumerate(coords)}
    size = region.size
    n = len(coords)

    def vec(row: Row) -> List[float]:
        v = [0.0] * n
        for i, k in row:
            v[at[i]] += k * size[i]
        return v

    prog = MatrixProgram(n)

    def flat(q: Form) -> List[Tuple[float, int, int]]:
        return [(float(k), prog.vector(vec(a)), prog.vector(vec(b))) for k, a, b in products(q) if a and b]

    prog.target = flat(target)
    t_mat = prog.matrix(prog.target)
    tau = max((abs(v) for row in t_mat for v in row), default=0.0)
    if tau == 0.0:
        raise SearchFailure("zero target matrix")
    prog.target = [(k / tau, a, b) for k, a, b in prog.target]
    for term in terms:
        fterms = flat(candidate_form(system, facts, term))
        norm = _rank2_frobenius_norm(prog.vectors, fterms)
        if norm == 0.0:
            raise ValueError("fact with an all-zero matrix")
        prog.facts.append([(c / norm, a, b) for c, a, b in fterms])
        prog.inequality.append(term[0] != "ez")
        prog.norms.append(norm)
    return prog, tau


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (`pip install 'physproof-forge[gpu]'`) is required for backend='torch'."
        ) from exc
    return torch


def _resolve_torch_device(torch_mod: Any, device: Optional[str]) -> Any:
    if device is None or device == "auto":
        if torch_mod.cuda.is_available():
            dev = torch_mod.device("cuda")
        else:
            dev = torch_mod.device("cpu")
    else:
        dev = torch_mod.device(device)
    if dev.type == "cuda":
        if not torch_mod.cuda.is_available():
            raise Fp64HardwareViolationError("CUDA device requested, but torch.cuda.is_available() is False.")
        idx = dev.index if dev.index is not None else torch_mod.cuda.current_device()
        assert_fp64_gpu_allowed(torch_mod.cuda.get_device_name(idx))
        torch_mod.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch_mod.backends, "cudnn"):
            torch_mod.backends.cudnn.allow_tf32 = False
    return dev


def _pack_programs_torch(
    torch_mod: Any,
    programs: Sequence[MatrixProgram],
    device: Any,
) -> Dict[str, Any]:
    """Pack a batch of heterogeneous `MatrixProgram`s into isolated FP64 GPU/CPU tensors.

    Dummy state indices `i >= n_b` carry identity diagonal on `target`, `Z`, `X` and zero
    entries in every `A_k` (including `A_M = I_active`), while dummy fact indices `m_b <= k < M`
    carry zero `A_k`, identity Schur diagonal `1.0`, and zero RHS, guaranteeing zero
    cross-contamination across padded batch entries.
    """
    dtype = torch_mod.float64
    assert_fp64_dtype(str(dtype))
    bsz = len(programs)
    ns = [p.dim for p in programs]
    ms = [len(p.facts) for p in programs]
    max_n = max(ns)
    max_m = max(ms)
    m1 = max_m + 1

    target = torch_mod.zeros((bsz, max_n, max_n), dtype=dtype, device=device)
    a_all = torch_mod.zeros((bsz, m1, max_n, max_n), dtype=dtype, device=device)
    ineq = torch_mod.zeros((bsz, max_m), dtype=torch_mod.bool, device=device)
    active_m = torch_mod.zeros((bsz, max_m), dtype=torch_mod.bool, device=device)
    active_n = torch_mod.zeros((bsz, max_n), dtype=torch_mod.bool, device=device)

    for b, prog in enumerate(programs):
        nb = prog.dim
        mb = len(prog.facts)
        active_n[b, :nb] = True
        active_m[b, :mb] = True
        if nb < max_n:
            idx_pad = torch_mod.arange(nb, max_n, device=device)
            target[b, idx_pad, idx_pad] = 1.0
        # Active identity matrix for scalar t always sits at fact slot `max_m`.
        idx_act = torch_mod.arange(nb, device=device)
        a_all[b, max_m, idx_act, idx_act] = 1.0

        if prog.vectors:
            vecs = torch_mod.tensor(prog.vectors, dtype=dtype, device=device)  # [V, nb]
        else:
            vecs = torch_mod.zeros((0, nb), dtype=dtype, device=device)

        if prog.target:
            t_c = torch_mod.tensor([c for c, _, _ in prog.target], dtype=dtype, device=device)
            t_p = torch_mod.tensor([p for _, p, _ in prog.target], dtype=torch_mod.long, device=device)
            t_q = torch_mod.tensor([q for _, _, q in prog.target], dtype=torch_mod.long, device=device)
            vp = vecs[t_p]  # [T, nb]
            vq = vecs[t_q]
            t_mat = 0.5 * (
                torch_mod.einsum("t,ti,tj->ij", t_c, vp, vq)
                + torch_mod.einsum("t,ti,tj->ij", t_c, vq, vp)
            )
            target[b, :nb, :nb] = t_mat

        if mb > 0:
            ineq[b, :mb] = torch_mod.tensor(prog.inequality, dtype=torch_mod.bool, device=device)
            f_idx_list: List[int] = []
            c_list: List[float] = []
            p_list: List[int] = []
            q_list: List[int] = []
            for k, fterms in enumerate(prog.facts):
                for c, p_id, q_id in fterms:
                    f_idx_list.append(k)
                    c_list.append(float(c))
                    p_list.append(p_id)
                    q_list.append(q_id)
            if f_idx_list:
                f_idx = torch_mod.tensor(f_idx_list, dtype=torch_mod.long, device=device)
                f_c = torch_mod.tensor(c_list, dtype=dtype, device=device)
                f_p = torch_mod.tensor(p_list, dtype=torch_mod.long, device=device)
                f_q = torch_mod.tensor(q_list, dtype=torch_mod.long, device=device)
                vp = vecs[f_p]  # [E, nb]
                vq = vecs[f_q]
                outer = (0.5 * f_c)[:, None, None] * (vp[:, :, None] * vq[:, None, :] + vq[:, :, None] * vp[:, None, :])
                a_sub = torch_mod.zeros((mb, nb, nb), dtype=dtype, device=device)
                a_sub.index_add_(0, f_idx, outer)
                a_all[b, :mb, :nb, :nb] = a_sub

    tri_i, tri_j = torch_mod.triu_indices(max_n, max_n, offset=0, device=device)
    svec_scale = torch_mod.where(
        tri_i == tri_j,
        torch_mod.ones(tri_i.shape, dtype=dtype, device=device),
        torch_mod.full(tri_i.shape, math.sqrt(2.0), dtype=dtype, device=device),
    )
    a_svec = a_all[:, :, tri_i, tri_j] * svec_scale[None, None, :]  # [B, M1, d_sym]
    active_nn = active_n[:, :, None] & active_n[:, None, :]

    return {
        "target": target,
        "a_all": a_all,
        "a_svec": a_svec,
        "tri_i": tri_i,
        "tri_j": tri_j,
        "svec_scale": svec_scale,
        "ineq": ineq,
        "active_m": active_m,
        "active_n": active_n,
        "active_nn": active_nn,
        "ns": ns,
        "ms": ms,
        "max_n": max_n,
        "max_m": max_m,
        "m1": m1,
    }


def _solve_chunk_torch(
    torch_mod: Any,
    programs: Sequence[MatrixProgram],
    *,
    device: Any,
    iterations: int = 60,
    tolerance: float = 1e-7,
) -> List[Solution]:
    """Vectorized batched HKM primal-dual predictor-corrector SDP solver in strict torch.float64."""
    if not programs:
        return []
    dtype = torch_mod.float64
    assert_fp64_dtype(str(dtype))
    packed = _pack_programs_torch(torch_mod, programs, device)
    target = packed["target"]          # [B, N, N]
    a_all = packed["a_all"]            # [B, M1, N, N]
    a_svec = packed["a_svec"]          # [B, M1, d_sym]
    tri_i = packed["tri_i"]
    tri_j = packed["tri_j"]
    svec_scale = packed["svec_scale"]  # [d_sym]
    ineq = packed["ineq"]              # [B, M] bool
    active_m = packed["active_m"]      # [B, M] bool
    active_n = packed["active_n"]      # [B, N] bool
    active_nn = packed["active_nn"]    # [B, N, N] bool
    ns = packed["ns"]
    ms = packed["ms"]
    max_n = packed["max_n"]
    max_m = packed["max_m"]
    m1 = packed["m1"]
    bsz = len(programs)

    active_nn_f = active_nn.to(dtype)
    ineq_f = ineq.to(dtype)
    pad_m_mask = ~active_m  # [B, M]
    pad_m1_mask = torch_mod.cat(
        [pad_m_mask, torch_mod.zeros((bsz, 1), dtype=torch_mod.bool, device=device)], dim=1
    )
    eye_n = torch_mod.eye(max_n, dtype=dtype, device=device).unsqueeze(0).expand(bsz, -1, -1)
    eye_m1 = torch_mod.eye(m1, dtype=dtype, device=device).unsqueeze(0)

    def to_svec(mat: Any) -> Any:
        return mat[:, tri_i, tri_j] * svec_scale[None, :]

    def apply_a(mat: Any) -> Any:
        # [<A_k, mat> for k in 0..M-1, <I_active, mat>] -> [B, M1]
        return torch_mod.bmm(a_svec, to_svec(mat).unsqueeze(-1)).squeeze(-1)

    def slack_matrix(x_vec: Any, t_vec: Any) -> Any:
        y_vec = torch_mod.cat([x_vec, t_vec.unsqueeze(-1)], dim=1)  # [B, M1]
        lin_comb = torch_mod.einsum("bm,bmij->bij", y_vec, a_all)
        return target - lin_comb

    # Initialization matching control/lifted_sdp.py verbatim.
    target_active = target * active_nn_f
    size = torch_mod.clamp(torch_mod.sqrt((target_active * target_active).sum(dim=(1, 2))), min=1.0)  # [B]
    big = 10.0 * size  # [B]
    ns_t = torch_mod.tensor(ns, dtype=dtype, device=device)  # [B]
    nu = ns_t + ineq_f.sum(dim=1)  # [B]

    x = torch_mod.where(ineq, big[:, None].expand(bsz, max_m), torch_mod.zeros((bsz, max_m), dtype=dtype, device=device))
    t = torch_mod.zeros((bsz,), dtype=dtype, device=device)
    z_diag = torch_mod.where(active_n, (big * ns_t)[:, None].expand(bsz, max_n), torch_mod.ones((bsz, max_n), dtype=dtype, device=device))
    z = torch_mod.diag_embed(z_diag)
    xm = eye_n.clone()
    xi = torch_mod.where(ineq, torch_mod.ones((bsz, max_m), dtype=dtype, device=device), torch_mod.ones((bsz, max_m), dtype=dtype, device=device))
    slack = torch_mod.where(ineq, x, torch_mod.ones((bsz, max_m), dtype=dtype, device=device))
    b_rhs = torch_mod.zeros((bsz, m1), dtype=dtype, device=device)
    b_rhs[:, max_m] = 1.0

    done = torch_mod.zeros((bsz,), dtype=torch_mod.bool, device=device)
    statuses = ["iteration_limit"] * bsz
    iters_done = [0] * bsz
    final_gaps = [float("inf")] * bsz
    best_t = [float("-inf")] * bsz
    best_x: List[Optional[List[float]]] = [None] * bsz
    arange_m = torch_mod.arange(max_m, device=device)
    arange_m1 = torch_mod.arange(m1, device=device)

    for it in range(1, iterations + 1):
        if bool(done.all().item()):
            break
        active_b = ~done
        low_z, info_z = torch_mod.linalg.cholesky_ex(z)
        lost = active_b & (info_z != 0)
        if bool(lost.any().item()):
            for b_i in torch_mod.nonzero(lost, as_tuple=False).flatten().tolist():
                statuses[b_i] = "lost_definiteness"
                iters_done[b_i] = it
            done = done | lost
            if bool(done.all().item()):
                break
        # Keep dummy factor safe on already-done/lost elements so batched ops never NaN.
        safe_low_z = torch_mod.where(done[:, None, None], eye_n, low_z)
        zi = torch_mod.cholesky_inverse(safe_low_z)
        zi = 0.5 * (zi + zi.transpose(-1, -2))

        exact = slack_matrix(x, t)
        rd = (exact - z) * active_nn_f
        rd_lp = (x - slack) * ineq_f
        rd_norm = torch_mod.sqrt((rd * rd).sum(dim=(1, 2)) + (rd_lp * rd_lp).sum(dim=1))

        ax = apply_a(xm)
        if max_m > 0:
            ax[:, :max_m] = ax[:, :max_m] - xi * ineq_f
        rp_norm = torch_mod.sqrt(((b_rhs - ax) ** 2).sum(dim=1))

        mu_num = (xm * z * active_nn_f).sum(dim=(1, 2)) + (xi * slack * ineq_f).sum(dim=1)
        mu = mu_num / nu
        gap = mu * nu

        # Best strictly feasible dual solution check.
        _, info_exact = torch_mod.linalg.cholesky_ex(exact)
        lp_pos = torch_mod.where(ineq, x > 0.0, torch_mod.ones_like(ineq)).all(dim=1)
        feas = (~done) & (rd_norm < 1e-9 * size) & (info_exact == 0) & lp_pos
        if bool(feas.any().item()):
            t_cpu = t.detach().cpu().tolist()
            x_cpu = x.detach().cpu().tolist()
            for b_i in torch_mod.nonzero(feas, as_tuple=False).flatten().tolist():
                if best_x[b_i] is None or t_cpu[b_i] > best_t[b_i]:
                    best_t[b_i] = float(t_cpu[b_i])
                    best_x[b_i] = [float(v) for v in x_cpu[b_i][: ms[b_i]]]

        gap_cpu = gap.detach().cpu().tolist()
        for b_i in torch_mod.nonzero(~done, as_tuple=False).flatten().tolist():
            final_gaps[b_i] = float(gap_cpu[b_i])
            iters_done[b_i] = it

        opt = (~done) & (gap < tolerance) & (rp_norm < 1e-6) & (rd_norm < 1e-6 * size)
        if bool(opt.any().item()):
            for b_i in torch_mod.nonzero(opt, as_tuple=False).flatten().tolist():
                statuses[b_i] = "optimal"
                iters_done[b_i] = it
            done = done | opt
            if bool(done.all().item()):
                break

        # Batched Schur complement via symmetric packed svec GEMM:
        # W_k = 0.5 * (Z^-1 A_k X + X A_k Z^-1); S_kl = <svec(W_k), svec(A_l)>.
        # Using einsum / batched matmul over [B, M1, N, N].
        za = torch_mod.matmul(zi.unsqueeze(1), a_all)             # [B, M1, N, N]
        w_mat = torch_mod.matmul(za, xm.unsqueeze(1))             # [B, M1, N, N]
        w_sym = 0.5 * (w_mat + w_mat.transpose(-1, -2))
        w_svec = w_sym[:, :, tri_i, tri_j] * svec_scale[None, None, :]  # [B, M1, d_sym]
        schur = torch_mod.bmm(w_svec, a_svec.transpose(-1, -2))         # [B, M1, M1]
        schur = 0.5 * (schur + schur.transpose(-1, -2))
        if max_m > 0:
            lp_diag = torch_mod.where(ineq, xi / slack, torch_mod.zeros_like(xi))
            schur[:, arange_m, arange_m] = schur[:, arange_m, arange_m] + lp_diag
        # Isolate padded fact rows/cols with diagonal 1.0.
        if bool(pad_m1_mask.any().item()):
            schur = torch_mod.where(pad_m1_mask[:, :, None] | pad_m1_mask[:, None, :], torch_mod.zeros_like(schur), schur)
            schur[:, arange_m1, arange_m1] = torch_mod.where(
                pad_m1_mask, torch_mod.ones((bsz, m1), dtype=dtype, device=device), schur[:, arange_m1, arange_m1]
            )

        # Per-element adaptive regularization matching lifted_sdp.py (mask out padded fact slots).
        active_diag = torch_mod.where(
            pad_m1_mask,
            torch_mod.zeros((bsz, m1), dtype=dtype, device=device),
            schur.diagonal(dim1=-2, dim2=-1),
        )
        diag_max = torch_mod.clamp(active_diag.amax(dim=1), min=1e-30)
        reg = 1e-13 * diag_max  # [B]
        fac = eye_m1.expand(bsz, -1, -1).clone()
        need_fac = ~done
        while bool(need_fac.any().item()):
            cand = schur + reg[:, None, None] * eye_m1
            cand_safe = torch_mod.where(done[:, None, None], eye_m1, cand)
            l_try, info_try = torch_mod.linalg.cholesky_ex(cand_safe)
            ok_now = need_fac & (info_try == 0)
            if bool(ok_now.any().item()):
                fac = torch_mod.where(ok_now[:, None, None], l_try, fac)
                need_fac = need_fac & (~ok_now)
            if not bool(need_fac.any().item()):
                break
            reg = torch_mod.where(need_fac, reg * 100.0 + 1e-300, reg)
            gave_up = need_fac & (reg >= 1e6)
            if bool(gave_up.any().item()):
                for b_i in torch_mod.nonzero(gave_up, as_tuple=False).flatten().tolist():
                    statuses[b_i] = "singular_schur"
                    iters_done[b_i] = it
                done = done | gave_up
                need_fac = need_fac & (~gave_up)
        if bool(done.all().item()):
            break

        zi_rd_x = torch_mod.bmm(torch_mod.bmm(zi, rd), xm)

        def direction(target_mu: Any, corr: Optional[Any], corr_lp: Optional[Any]) -> Tuple[Any, Any, Any, Any, Any]:
            rhs_mat = zi_rd_x - target_mu[:, None, None] * zi
            if corr is not None:
                rhs_mat = rhs_mat + corr
            rhs_sym = 0.5 * (rhs_mat + rhs_mat.transpose(-1, -2))
            rhs = b_rhs + apply_a(rhs_sym)
            if max_m > 0:
                lp_term = rd_lp * xi - target_mu[:, None]
                if corr_lp is not None:
                    lp_term = lp_term + corr_lp
                rhs[:, :max_m] = rhs[:, :max_m] - torch_mod.where(ineq, lp_term / slack, torch_mod.zeros_like(xi))
            rhs = torch_mod.where(pad_m1_mask, torch_mod.zeros_like(rhs), rhs)
            dy = torch_mod.cholesky_solve(rhs.unsqueeze(-1), fac).squeeze(-1)
            dy = torch_mod.where(pad_m1_mask, torch_mod.zeros_like(dy), dy)
            dz = (rd - torch_mod.einsum("bm,bmij->bij", dy, a_all)) * active_nn_f
            zdzx = torch_mod.bmm(torch_mod.bmm(zi, dz), xm)
            dx = target_mu[:, None, None] * zi - xm - zdzx
            if corr is not None:
                dx = dx - corr
            dx = 0.5 * (dx + dx.transpose(-1, -2)) * active_nn_f
            ds = (rd_lp + dy[:, :max_m]) * ineq_f if max_m > 0 else torch_mod.zeros((bsz, 0), dtype=dtype, device=device)
            if max_m > 0:
                num_dxi = target_mu[:, None] - xi * ds
                if corr_lp is not None:
                    num_dxi = num_dxi - corr_lp
                dxi = torch_mod.where(ineq, num_dxi / slack - xi, torch_mod.zeros_like(xi))
            else:
                dxi = torch_mod.zeros((bsz, 0), dtype=dtype, device=device)
            return dy, dz, dx, ds, dxi

        def longest(mat: Any, step: Any, vals: Any, dvals: Any) -> Any:
            a = torch_mod.ones((bsz,), dtype=dtype, device=device)
            if max_m > 0:
                neg = ineq & (dvals < 0.0)
                ratio = torch_mod.where(neg, -0.95 * vals / torch_mod.where(neg, dvals, -torch_mod.ones_like(dvals)), torch_mod.ones_like(vals))
                a = torch_mod.minimum(a, ratio.amin(dim=1))
            found = done.clone()
            out_a = torch_mod.zeros((bsz,), dtype=dtype, device=device)
            cur_a = a.clone()
            while bool((~found & (cur_a > 1e-9)).any().item()):
                probe = mat + cur_a[:, None, None] * step
                probe_safe = torch_mod.where(found[:, None, None], eye_n, probe)
                _, info_p = torch_mod.linalg.cholesky_ex(probe_safe)
                ok_p = (~found) & (info_p == 0)
                out_a = torch_mod.where(ok_p, cur_a, out_a)
                found = found | ok_p
                cur_a = torch_mod.where(~found, cur_a * 0.8, cur_a)
            return out_a

        zero_mu = torch_mod.zeros((bsz,), dtype=dtype, device=device)
        dy, dz, dx, ds, dxi = direction(zero_mu, None, None)
        ap = longest(xm, dx, xi, dxi)
        ad = longest(z, dz, slack, ds)
        xm_aff = xm + ap[:, None, None] * dx
        z_aff = z + ad[:, None, None] * dz
        mu_aff = (
            (xm_aff * z_aff * active_nn_f).sum(dim=(1, 2))
            + ((xi + ap[:, None] * dxi) * (slack + ad[:, None] * ds) * ineq_f).sum(dim=1)
        ) / nu
        sigma = torch_mod.where(
            mu_aff > 0.0,
            torch_mod.clamp((mu_aff / torch_mod.clamp(mu, min=1e-300)) ** 2, min=1e-3, max=1.0),
            torch_mod.full_like(mu, 1e-3),
        )
        corr = torch_mod.bmm(torch_mod.bmm(zi, dz), dx)
        corr_lp = (ds * dxi) * ineq_f if max_m > 0 else None
        dy, dz, dx, ds, dxi = direction(sigma * mu, corr, corr_lp)
        ap = longest(xm, dx, xi, dxi)
        ad = longest(z, dz, slack, ds)
        ap = torch_mod.where(ap < 1.0, torch_mod.clamp(0.95 * ap, max=1.0), torch_mod.ones_like(ap))
        ad = torch_mod.where(ad < 1.0, torch_mod.clamp(0.95 * ad, max=1.0), torch_mod.ones_like(ad))

        stalled = (~done) & (torch_mod.maximum(ap, ad) < 1e-7)
        if bool(stalled.any().item()):
            for b_i in torch_mod.nonzero(stalled, as_tuple=False).flatten().tolist():
                statuses[b_i] = "stalled"
                iters_done[b_i] = it
            done = done | stalled
            if bool(done.all().item()):
                break

        keep_upd = (~done).to(dtype)
        ap_u = ap * keep_upd
        ad_u = ad * keep_upd
        xm = xm + ap_u[:, None, None] * dx
        z = z + ad_u[:, None, None] * dz
        if max_m > 0:
            xi = xi + (ap_u[:, None] * dxi) * ineq_f
            slack = slack + (ad_u[:, None] * ds) * ineq_f
            x = x + (ad_u[:, None] * dy[:, :max_m]) * active_m.to(dtype)
        t = t + ad_u * dy[:, max_m]

    x_final = x.detach().cpu().tolist()
    solutions: List[Solution] = []
    for b_i in range(bsz):
        if best_x[b_i] is None:
            solutions.append(
                Solution(
                    float("-inf"),
                    [float(v) for v in x_final[b_i][: ms[b_i]]],
                    final_gaps[b_i],
                    iters_done[b_i],
                    statuses[b_i],
                )
            )
        else:
            solutions.append(
                Solution(best_t[b_i], best_x[b_i], final_gaps[b_i], iters_done[b_i], statuses[b_i])
            )
    return solutions


def solve_batch(
    programs: Sequence[MatrixProgram],
    *,
    backend: str = "auto",
    device: Optional[str] = None,
    iterations: int = 60,
    tolerance: float = 1e-7,
    chunk_size: Optional[int] = None,
    max_batch_bytes: int = DEFAULT_MAX_BATCH_BYTES,
) -> List[Solution]:
    """Solve a batch of `MatrixProgram`s in strict IEEE-754 FP64.

    `backend`:
      - `"stdlib"`: pure-Python `control.lifted_sdp.solve` (always available, zero deps).
      - `"torch"`: vectorized FP64 PyTorch solver (strictly A100/H100 when on CUDA).
      - `"cuda_ptx"`: pure-stdlib CUDA Driver API (`libcuda.so.1`) PTX 8.0 strict-FP64 solver.
      - `"auto"`: uses `"torch"` if available (on A100/H100 CUDA, else CPU FP64), else `"stdlib"`.
    """
    if not programs:
        return []
    mode = str(backend or "auto").strip().lower()
    if mode not in ("auto", "stdlib", "torch", "cuda_ptx"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'stdlib', 'torch', or 'cuda_ptx'.")

    if mode == "cuda_ptx":
        from control.lifted_sdp_cuda import solve_batch_cuda_ptx

        return solve_batch_cuda_ptx(programs, iterations=iterations, tolerance=tolerance)

    use_torch = False
    torch_mod = None
    dev = None
    if mode == "torch":
        torch_mod = _import_torch()
        dev = _resolve_torch_device(torch_mod, device)
        use_torch = True
    elif mode == "auto":
        try:
            torch_mod = _import_torch()
            if device is not None:
                dev = _resolve_torch_device(torch_mod, device)
                use_torch = True
            elif torch_mod.cuda.is_available():
                try:
                    dev = _resolve_torch_device(torch_mod, "cuda")
                    use_torch = True
                except Fp64HardwareViolationError:
                    # Non-A100/H100 local GPU: fail closed on CUDA, fall back cleanly to CPU FP64.
                    dev = torch_mod.device("cpu")
                    use_torch = True
            else:
                dev = torch_mod.device("cpu")
                use_torch = True
        except RuntimeError:
            use_torch = False

    if not use_torch:
        return [solve_stdlib(p, iterations=iterations, tolerance=tolerance) for p in programs]

    # Group by similar (dim, m) buckets so padding stays tight and memory stays under max_batch_bytes.
    indexed = sorted(enumerate(programs), key=lambda kv: (kv[1].dim, len(kv[1].facts)))
    out: List[Optional[Solution]] = [None] * len(programs)
    pos = 0
    while pos < len(indexed):
        # Estimate bytes per item for a chunk starting at `pos`.
        chunk: List[Tuple[int, MatrixProgram]] = []
        max_n = 0
        max_m = 0
        while pos < len(indexed):
            idx_p, prog = indexed[pos]
            cand_n = max(max_n, prog.dim)
            cand_m = max(max_m, len(prog.facts)) + 1
            est_bytes = (len(chunk) + 1) * 8 * (4 * cand_m * cand_n * cand_n + 3 * cand_m * cand_m)
            if chunk and chunk_size is not None and len(chunk) >= chunk_size:
                break
            if chunk and est_bytes > max_batch_bytes:
                break
            # Avoid extreme shape mismatch (>2x fact padding) within one chunk.
            if chunk and (cand_m > 2 * (len(chunk[0][1].facts) + 1) + 16 or cand_n > 2 * chunk[0][1].dim + 8):
                break
            chunk.append((idx_p, prog))
            max_n = cand_n
            max_m = max(max_m, len(prog.facts))
            pos += 1
        chunk_sols = _solve_chunk_torch(
            torch_mod,
            [p for _, p in chunk],
            device=dev,
            iterations=iterations,
            tolerance=tolerance,
        )
        for (idx_p, _), sol in zip(chunk, chunk_sols):
            out[idx_p] = sol
    return [s for s in out if s is not None]


def round_solution_to_proof(
    system: LiftedSystem,
    region: Region,
    target: Form,
    facts: Sequence[Fact],
    terms: Sequence[Term],
    prog: MatrixProgram,
    tau: float,
    sol: Solution,
    coords: Sequence[int],
) -> Proof:
    """Exact integer rounding and verification, identical to `control/lifted_search.py`."""
    if not sol.t > 0:
        raise SearchFailure(f"non-positive margin {sol.t:.2e} ({sol.status})")
    size = region.size
    n = len(coords)
    x = [v / m for v, m in zip(sol.x, prog.norms)]
    norms = prog.norms
    t = sol.t

    k = max(0, math.ceil(math.log2(max(1e-300, 4 * sum(norms) / (tau * t)))))
    fine = t / (16.0 * n * n * max(size[c] for c in coords))
    k = max(k, math.ceil(-math.log2(tau * fine * fine)))
    mult = [int(round(v * tau * 2.0**k)) for v in x]
    chosen = [(tm, m if tm[0] == "ez" else max(m, 0)) for tm, m in zip(terms, mult)]
    chosen = [(tm, m) for tm, m in chosen if m]
    residual = form_matrix(target, k=1 << k)
    for tm, m in chosen:
        form_matrix(candidate_form(system, facts, tm), residual, -m)
    unit_scale = tau * 2.0**k
    r = [[residual.get((i, j), 0) for j in coords] for i in coords]
    y = [[r[i][j] * size[coords[i]] * size[coords[j]] / unit_scale for j in range(n)] for i in range(n)]
    for i in range(n):
        y[i][i] -= t / 2
    low = cholesky(y)
    if low is None:
        raise SearchFailure("rounding used up the margin")
    root = math.sqrt(unit_scale)
    u = max(0, math.floor(math.log2(root * fine)))
    out: List[Term] = [_with_multiplier(tm, m) for tm, m in chosen]
    for c in range(n):
        col = [int(round(low[i][c] * root / size[coords[i]] / 2.0**u)) if i >= c else 0 for i in range(n)]
        if any(col):
            out.append(("sq", 1 << (2 * u), tuple((coords[i], v) for i, v in enumerate(col) if v)))
            for i in range(c, n):
                if col[i]:
                    for j in range(c, n):
                        r[i][j] -= (col[i] * col[j]) << (2 * u)
    for i in range(n):
        left = r[i][i] - sum(abs(r[i][j]) for j in range(n) if j != i)
        if left < 0:
            raise SearchFailure("rounding error exceeds the margin")
        if left:
            out.append(("sq", left, unit(coords[i])))
        for j in range(i + 1, n):
            if r[i][j]:
                out.append(("sq", abs(r[i][j]), ((coords[i], 1), (coords[j], 1 if r[i][j] > 0 else -1))))
    draft = Proof(k, 0, 0, tuple(out))
    q = proof_form(system, facts, target, draft)
    b = max(1, *form_parts(q, 1, 1)).bit_length()
    w = -(-max(form_parts(q, 1 << b, 1)).bit_length() // b)
    proof = Proof(k, b, w, tuple(out))
    if not check_proof(system, facts, target, proof):
        raise SearchFailure("internal error: the rounded identity is not exact")
    return proof


def prove_targets_batch(
    system: LiftedSystem,
    region: Region,
    facts: Sequence[Fact],
    items: Sequence[Tuple[str, Form, Sequence[Term]]],
    *,
    backend: str = "auto",
    device: Optional[str] = None,
    iterations: int = 60,
    keep: float = 1e-5,
    prune_cuts: Optional[Sequence[float]] = None,
    min_prune_ratio: float = 0.3,
) -> List[Tuple[Optional[Proof], Optional[str]]]:
    """Prove multiple `(name, target, candidates)` inequalities in batched FP64 + exact rounding."""
    if not items:
        return []
    results: List[Tuple[Optional[Proof], Optional[str]]] = [(None, None)] * len(items)
    pending: List[Tuple[int, str, Form, List[Term], List[int], MatrixProgram, float]] = []

    for idx_item, (name, target, candidates) in enumerate(items):
        if not any(form_matrix(target).values()):
            draft = Proof(0, 0, 0, ())
            q = proof_form(system, facts, target, draft)
            b = max(1, *form_parts(q, 1, 1)).bit_length()
            w = -(-max(form_parts(q, 1 << b, 1)).bit_length() // b)
            p0 = Proof(0, b, w, ())
            if not check_proof(system, facts, target, p0):
                results[idx_item] = (None, f"{name}: zero target failed check_proof")
            else:
                results[idx_item] = (p0, None)
            continue
        coords = sorted(set().union(*map(coordinates, [target] + [candidate_form(system, facts, t) for t in candidates])))
        terms = list(candidates)
        prog, tau = build_matrix_program_fast(system, region, target, facts, terms, coords)
        pending.append((idx_item, name, target, terms, coords, prog, tau))

    if not pending:
        return results

    sols = solve_batch([p[5] for p in pending], backend=backend, device=device, iterations=iterations)

    cuts = tuple(prune_cuts) if prune_cuts is not None else (keep * 100.0, keep * 10.0, keep)
    mode_norm = str(backend or "auto").strip().lower()
    if mode_norm in ("stdlib", "cuda_ptx"):
        # On sequential stdlib or single-stream CUDA PTX, stop at the first working pruning cut.
        for item_tuple, sol in zip(pending, sols):
            idx_item, name, target, terms, coords, prog, tau = item_tuple
            if not sol.t > 0:
                results[idx_item] = (None, f"{name}: best margin {sol.t:.2e} ({sol.status}, {len(terms)} terms)")
                continue
            chosen_terms, chosen_prog, chosen_tau, chosen_sol = terms, prog, tau, sol
            top = max((abs(v) for v in sol.x), default=0.0)
            seen_len = {len(terms)}
            for cut in sorted(cuts, reverse=True):
                kept = [t for t, v in zip(terms, sol.x) if abs(v) > cut * top]
                if not kept or len(kept) in seen_len:
                    continue
                seen_len.add(len(kept))
                p2, tau2 = build_matrix_program_fast(system, region, target, facts, kept, coords)
                s2 = solve_batch([p2], backend=mode_norm, device=device, iterations=iterations)[0]
                if s2.t > min_prune_ratio * sol.t:
                    try:
                        proof = round_solution_to_proof(system, region, target, facts, kept, p2, tau2, s2, coords)
                        results[idx_item] = (proof, None)
                        break
                    except SearchFailure:
                        continue
            if results[idx_item][0] is None:
                try:
                    proof = round_solution_to_proof(
                        system, region, target, facts, chosen_terms, chosen_prog, chosen_tau, chosen_sol, coords
                    )
                    results[idx_item] = (proof, None)
                except SearchFailure as exc:
                    results[idx_item] = (None, f"{name}: {exc}")
        return results

    prune_jobs: List[Tuple[int, float, List[Term], MatrixProgram, float]] = []
    for p_i, (item_tuple, sol) in enumerate(zip(pending, sols)):
        idx_item, name, target, terms, coords, prog, tau = item_tuple
        if not sol.t > 0:
            results[idx_item] = (None, f"{name}: best margin {sol.t:.2e} ({sol.status}, {len(terms)} terms)")
            continue
        top = max((abs(v) for v in sol.x), default=0.0)
        seen_len = {len(terms)}
        for cut in cuts:
            kept = [t for t, v in zip(terms, sol.x) if abs(v) > cut * top]
            if not kept or len(kept) in seen_len:
                continue
            seen_len.add(len(kept))
            p2, tau2 = build_matrix_program_fast(system, region, target, facts, kept, coords)
            prune_jobs.append((p_i, cut, kept, p2, tau2))

    prune_sols = (
        solve_batch([j[3] for j in prune_jobs], backend=backend, device=device, iterations=iterations)
        if prune_jobs
        else []
    )
    pruned_by_item: Dict[int, List[Tuple[float, List[Term], MatrixProgram, float, Solution]]] = {}
    for (p_i, cut, kept, p2, tau2), s2 in zip(prune_jobs, prune_sols):
        pruned_by_item.setdefault(p_i, []).append((cut, kept, p2, tau2, s2))

    for p_i, (item_tuple, sol) in enumerate(zip(pending, sols)):
        idx_item, name, target, terms, coords, prog, tau = item_tuple
        if results[idx_item][1] is not None:
            continue
        chosen_terms, chosen_prog, chosen_tau, chosen_sol = terms, prog, tau, sol
        # Prefer the sparsest pruned set (largest cut) retaining >= 30% of the full margin.
        candidates_pruned = sorted(pruned_by_item.get(p_i, ()), key=lambda row: -row[0])
        for _cut, kept, p2, tau2, s2 in candidates_pruned:
            if s2.t > min_prune_ratio * sol.t:
                try:
                    proof = round_solution_to_proof(system, region, target, facts, kept, p2, tau2, s2, coords)
                    results[idx_item] = (proof, None)
                    break
                except SearchFailure:
                    continue
        if results[idx_item][0] is None:
            try:
                proof = round_solution_to_proof(
                    system, region, target, facts, chosen_terms, chosen_prog, chosen_tau, chosen_sol, coords
                )
                results[idx_item] = (proof, None)
            except SearchFailure as exc:
                results[idx_item] = (None, f"{name}: {exc}")

    return results


def find_certificate_fast(
    system: LiftedSystem,
    *,
    backend: str = "auto",
    device: Optional[str] = None,
    seed: int = 0,
    iterations: int = 60,
    aggressive_prune: bool = False,
) -> Certificate:
    """Search for a complete exact certificate using batched FP64 SDPs and exact rounding."""
    if not (system.c > 0 and system.eps <= system.c and system.rn <= 1 << system.m):
        raise SearchFailure("a claim needs c > 0, eps <= c and a rate of at most 1")
    region = Region(system, seed=seed)
    facts = circuit_facts(system)
    steps: List[Step] = []
    one = unit(system.one)
    at = lambda label: index(facts, label)

    def structural(limit: Optional[int] = None) -> List[Term]:
        ks = range(len(system.ops) if limit is None else limit)
        terms: List[Term] = [("hh", at("region"))]
        for k in ks:
            op = system.ops[k]
            if op.kind == "relu":
                terms += [("ez", at(f"rt{k}")), ("gg", at(f"r{k}"), at("one")), ("gg", at(f"t{k}"), at("one"))]
            elif op.kind == "mul":
                terms.append(("ez", at(f"w{k}")))
                if any(f.label == f"s{k}sector" for f in facts):
                    terms.append(("hh", at(f"s{k}sector")))
            else:
                terms += [
                    ("gg", at(f"lo{k}"), at("one")),
                    ("gg", at(f"hi{k}"), at("one")),
                    ("gg", at(f"lo{k}"), at(f"hi{k}")),
                ]
        return terms

    def registers(row: Row) -> int:
        return max([i - system.n for i, _ in row if i > system.n], default=0)

    # Phase 1: Derive neuron sign facts and multiplication sector bounds.
    # For each mul op, batch all 5 candidate paddings for both lower and upper bounds at once.
    pads = (0.02, 0.05, 0.12, 0.3, 1.0)
    for k, op in enumerate(system.ops):
        if op.kind == "relu":
            lo, hi = region.range(op.a)
            if lo > 0 or hi < 0:
                g = op.a if lo > 0 else tuple((i, -v) for i, v in op.a)
                res = prove_targets_batch(
                    system,
                    region,
                    facts,
                    [(f"sign of neuron {k}", sym(g, one), structural(registers(op.a)))],
                    backend=backend,
                    device=device,
                    iterations=iterations,
                )
                proof, err = res[0]
                if proof is None:
                    raise SearchFailure(err or f"sign of neuron {k} failed")
                step = Step("lin", (proof,), g=g)
                steps.append(step)
                facts = apply_step(system, facts, step, f"on{k}" if lo > 0 else f"off{k}")
        elif op.kind == "mul":
            lo, hi = region.range(op.a)
            limit = registers(op.a)
            i = at(f"w{k}")
            base_terms = structural(limit)
            if str(backend or "auto").strip().lower() in ("stdlib", "cuda_ptx"):
                p_lo, lo_i = None, 0
                for pad in pads:
                    v_lo = _round_down(lo - pad * (hi - lo))
                    pr, _ = prove_targets_batch(
                        system,
                        region,
                        facts,
                        [(f"lower bound {k} pad={pad}", sym(above(system, op.a, v_lo), one), base_terms)],
                        backend=backend,
                        device=device,
                        iterations=iterations,
                    )[0]
                    if pr is not None:
                        p_lo, lo_i = pr, v_lo
                        break
                p_hi, hi_i = None, 0
                for pad in pads:
                    v_hi = _round_up(hi + pad * (hi - lo))
                    pr, _ = prove_targets_batch(
                        system,
                        region,
                        facts,
                        [(f"upper bound {k} pad={pad}", sym(below(system, op.a, v_hi), one), base_terms)],
                        backend=backend,
                        device=device,
                        iterations=iterations,
                    )[0]
                    if pr is not None:
                        p_hi, hi_i = pr, v_hi
                        break
            else:
                batch_items: List[Tuple[str, Form, Sequence[Term]]] = []
                lo_vals: List[int] = []
                hi_vals: List[int] = []
                for pad in pads:
                    v_lo = _round_down(lo - pad * (hi - lo))
                    lo_vals.append(v_lo)
                    batch_items.append((f"lower bound {k} pad={pad}", sym(above(system, op.a, v_lo), one), base_terms))
                for pad in pads:
                    v_hi = _round_up(hi + pad * (hi - lo))
                    hi_vals.append(v_hi)
                    batch_items.append((f"upper bound {k} pad={pad}", sym(below(system, op.a, v_hi), one), base_terms))
                solved = prove_targets_batch(
                    system, region, facts, batch_items, backend=backend, device=device, iterations=iterations
                )
                p_lo, lo_i = None, 0
                for idx_p, (pr, _err) in enumerate(solved[: len(pads)]):
                    if pr is not None:
                        p_lo, lo_i = pr, lo_vals[idx_p]
                        break
                p_hi, hi_i = None, 0
                for idx_p, (pr, _err) in enumerate(solved[len(pads) :]):
                    if pr is not None:
                        p_hi, hi_i = pr, hi_vals[idx_p]
                        break
            if p_lo is None:
                raise SearchFailure(f"no lower bound for factor {k}")
            if p_hi is None:
                raise SearchFailure(f"no upper bound for factor {k}")
            step = Step("rng", (p_lo, p_hi), i=i, lo=lo_i, hi=hi_i)
            steps.append(step)
            facts = apply_step(system, facts, step, f"s{k}")

    # Phase 2: Batch ALL safety row proofs simultaneously.
    safe_names = system.safe_names or tuple(str(i) for i in range(len(system.safe)))
    safe_items = [
        (f"safety row {nm}", sym(row, one), structural(registers(row)))
        for nm, row in zip(safe_names, system.safe)
    ]
    safe_res = prove_targets_batch(
        system, region, facts, safe_items, backend=backend, device=device, iterations=iterations
    )
    safe_proofs: List[Proof] = []
    for nm, (pr, err) in zip(safe_names, safe_res):
        if pr is None:
            raise SearchFailure(err or f"safety row {nm} failed")
        safe_proofs.append(pr)

    # Phase 3: Main decrease inequality (with wider pruning ladder for large networks).
    terms = structural()
    neurons = [k for k, op in enumerate(system.ops) if op.kind == "relu"]
    for k in neurons:
        for sign, other in (("on", "t"), ("off", "r")):
            if any(f.label == f"{sign}{k}" for f in facts):
                terms.append(("gg", at(f"{sign}{k}"), at(f"{other}{k}")))
    sides = [(k, at(f"{s}{k}")) for k in neurons for s in "rt"]
    terms += [("gg", i, j) for a, (k, i) in enumerate(sides) for m, j in sides[a + 1 :] if m != k]
    if not system.eps:
        terms = [t for t in terms if system.one not in coordinates(candidate_form(system, facts, t))]

    prune_cuts = (1e-1, 1e-2, 1e-3, 1e-4) if aggressive_prune else (1e-3, 1e-4, 1e-5)
    main_res = prove_targets_batch(
        system,
        region,
        facts,
        [("decrease", main_target(system), terms)],
        backend=backend,
        device=device,
        iterations=iterations,
        prune_cuts=prune_cuts,
        min_prune_ratio=0.05 if aggressive_prune else 0.3,
    )
    main_proof, main_err = main_res[0]
    if main_proof is None:
        raise SearchFailure(main_err or "decrease failed")

    cert = Certificate(tuple(steps), main_proof, tuple(safe_proofs))
    if not check(system, cert):
        raise SearchFailure("internal error: assembled certificate failed exact checker")
    return cert
