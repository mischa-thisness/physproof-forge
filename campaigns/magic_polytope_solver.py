#!/usr/bin/env python3
"""Local GPU/CPU FP64 Column-Generation + Exact CRT Magic-State Certificate Solver (n = 1..5).

Pure Python >= 3.10 standard library at top-level import (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero PII / local paths / secrets). Heavy numerical packages
(`numpy`, `scipy`, `torch`) are imported lazily ONLY inside the local solver execution paths.

Epistemic Contract:
  A floating-point LP / GPU solver never proves anything. Symmetry compression and GPU FP64
  batched Walsh-Hadamard pricing are used ONLY inside the untrusted certificate finder:
    1. Auto-detect exact stabilizer-polytope symmetries (qubit permutations, single-qubit and
       diagonal Clifford gates, global transpose) preserving the exact target Pauli vector;
    2. Solve the symmetry-compressed LP via GPU/CPU FP64 batched WHT column generation;
    3. Polish the dual witness into exact small-denominator rationals `Y / D_y` in `Q^{4^n}`
       and exhaustively verify `max_{s in stab(n)} |Y . s| <= D_y` across ALL `|stab(n)|`
       stabilizer states (`1,080` at n=3, `36,720` at n=4, `2,423,520` at n=5) with ZERO
       symmetry assumptions;
    4. Extract a sparse primal decomposition strictly on the exact tight dual face
       `T(y) = {s in stab(n) : |Y . s| == D_y}` and solve its weights EXACTLY in `Q` or
       `Q(sqrt(d))` via multi-prime CRT + Wang rational reconstruction;
    5. Independently verify every emitted certificate via
       `campaigns/magic_polytope_cert.py::verify_exact_magic_certificate` in pure stdlib
       exact `int` / `Fraction` / `QuadRat` arithmetic.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

from campaigns.magic_polytope_cert import (
    HAMAGUCHI_HAMADA_YOSHIOKA_2311_01362_TABLES,
    HEINRICH_GROSS_1807_10296_TABLES,
    HOWARD_CAMPBELL_1609_07488_TABLES,
    MAGIC_STATE_CATALOG,
    build_exact_state_target,
    compare_against_heinrich_gross,
    compare_against_literature,
    verify_exact_magic_bundle,
    verify_exact_magic_certificate,
)
from guards.magic_farkas_guard import (
    EXACT_FIELD_RADICANDS,
    KERNEL_AUTHORITY,
    SCHEMA_MAGIC_EXACT_BUNDLE,
    SCHEMA_MAGIC_EXACT_CERT,
    QuadRat,
    bits_to_full_pauli_index,
    expected_stabilizer_count,
    full_pauli_index_to_bits,
)

# 32 distinct primes just below 2^30 (product > 2^950) so p^2 < 2^60 fits safely in int64.
_CRT_PRIMES: tuple[int, ...] = (
    1073741789, 1073741783, 1073741741, 1073741723,
    1073741719, 1073741717, 1073741689, 1073741671,
    1073741663, 1073741651, 1073741621, 1073741567,
    1073741561, 1073741527, 1073741503, 1073741477,
    1073741467, 1073741441, 1073741419, 1073741399,
    1073741387, 1073741381, 1073741371, 1073741357,
    1073741333, 1073741323, 1073741311, 1073741287,
    1073741237, 1073741213, 1073741189, 1073741177,
)

DEFAULT_CAMPAIGN_STATES: tuple[str, ...] = (
    # 3-qubit suite (1,080 states)
    "3q_ccz",
    "3q_hoggar",
    "3q_h_tensor3",
    "3q_t_tensor3",
    "3q_w3",
    "3q_cs_tri",
    # 4-qubit suite (36,720 states)
    "4q_h_tensor4",
    "4q_t_tensor4",
    "4q_choi_u2",
    "4q_cccz",
    "4q_cs_tensor2",
    "4q_w4",
    "4q_dicke_4_2",
    "4q_cs_ring4",
    "4q_ccz123_cs34",
    "4q_h_otimes_ccz",
    # 5-qubit suite (2,423,520 states)
    "5q_h_tensor5",
    "5q_t_tensor5",
    "5q_ccccz",
    "5q_cs_otimes_ccz",
    "5q_w5",
    "5q_dicke_5_2",
    "5q_ccz123_ccz345",
    "5q_cs_ring5",
)


class MagicSolverError(RuntimeError):
    """Raised when the untrusted LP / CRT certificate finder fails to produce a valid witness."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Multi-Prime CRT + Wang Rational Reconstruction
# ---------------------------------------------------------------------------


def wang_rational_reconstruct(u: int, modulus: int) -> Fraction | None:
    """Recover unique exact `Fraction(num, den)` with `|num|, den < sqrt(modulus / 2)` s.t. `num == u*den (mod modulus)`."""
    if modulus < 3:
        return None
    u_mod = u % modulus
    if u_mod == 0:
        return Fraction(0)
    bound = math.isqrt(modulus // 2)
    r0, r1 = modulus, u_mod
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1 = -r1
        t1 = -t1
    if t1 == 0 or t1 > bound or math.gcd(abs(r1), t1) != 1:
        return None
    if (r1 - u_mod * t1) % modulus != 0:
        return None
    return Fraction(r1, t1)


def _solve_square_mod_p_multi(
    mat: Sequence[Sequence[int]],
    rhs_cols: Sequence[Sequence[int]],
    p: int,
) -> list[list[int]] | None:
    """Exact forward Gaussian elimination + back-substitution mod prime `p` (`p < 2^30`) for multiple RHS."""
    r = len(mat)
    k_rhs = len(rhs_cols)
    if r >= 32:
        try:
            import numpy as np

            # Always reduce mod p in Python int before int64 conversion so big integers never overflow!
            aug_np = np.empty((r, r + k_rhs), dtype=np.int64)
            aug_np[:, :r] = np.asarray([[v % p for v in row] for row in mat], dtype=np.int64)
            for c_i, col_rhs in enumerate(rhs_cols):
                aug_np[:, r + c_i] = np.asarray([v % p for v in col_rhs], dtype=np.int64)
            for col in range(r):
                nz = np.flatnonzero(aug_np[col:, col])
                if nz.size == 0:
                    return None
                piv = col + int(nz[0])
                if piv != col:
                    tmp = aug_np[col, col:].copy()
                    aug_np[col, col:] = aug_np[piv, col:]
                    aug_np[piv, col:] = tmp
                inv = pow(int(aug_np[col, col]), p - 2, p)
                aug_np[col, col:] = (aug_np[col, col:] * inv) % p
                if col + 1 < r:
                    factors = aug_np[col + 1 :, col]
                    active = np.flatnonzero(factors)
                    if active.size:
                        idx = col + 1 + active
                        aug_np[idx, col:] = (
                            aug_np[idx, col:] - factors[active, None] * aug_np[col, col:][None, :]
                        ) % p
            # Back-substitution
            sol = aug_np[:, r:].copy()
            for row in range(r - 1, -1, -1):
                if row + 1 < r:
                    # Dot product of aug_np[row, row+1:r] with sol[row+1:r, :] mod p (chunked to prevent int64 overflow)
                    row_tail = aug_np[row, row + 1 : r]
                    nz_t = np.flatnonzero(row_tail)
                    if nz_t.size:
                        for c_i in range(k_rhs):
                            acc_v = int(sol[row, c_i])
                            vals_r = row_tail[nz_t]
                            vals_s = sol[row + 1 + nz_t, c_i]
                            # Each product < p^2 < 2^60; sum <= 1024 terms would exceed 2^63, so mod per product
                            prod_mod = (vals_r * vals_s) % p
                            acc_v = (acc_v - int(prod_mod.sum() % p)) % p
                            sol[row, c_i] = acc_v
            return [[int(v) for v in sol[:, c_i].tolist()] for c_i in range(k_rhs)]
        except ImportError:
            pass

    aug = [
        [(mat[i][j] % p) for j in range(r)] + [rhs_cols[c_i][i] % p for c_i in range(k_rhs)]
        for i in range(r)
    ]
    for col in range(r):
        piv = -1
        for row in range(col, r):
            if aug[row][col] != 0:
                piv = row
                break
        if piv == -1:
            return None
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv = pow(aug[col][col], p - 2, p)
        piv_row = aug[col]
        for j in range(col, r + k_rhs):
            piv_row[j] = (piv_row[j] * inv) % p
        for row in range(col + 1, r):
            factor = aug[row][col]
            if factor != 0:
                cur = aug[row]
                for j in range(col, r + k_rhs):
                    cur[j] = (cur[j] - factor * piv_row[j]) % p
    sol_py = [[aug[i][r + c_i] for i in range(r)] for c_i in range(k_rhs)]
    for row in range(r - 1, -1, -1):
        cur_row = aug[row]
        for c_i in range(k_rhs):
            s = sol_py[c_i][row]
            for j in range(row + 1, r):
                v = cur_row[j]
                if v != 0:
                    s = (s - v * sol_py[c_i][j]) % p
            sol_py[c_i][row] = s
    return sol_py


def _solve_square_mod_p(
    mat: Sequence[Sequence[int]],
    rhs: Sequence[int],
    p: int,
) -> list[int] | None:
    res = _solve_square_mod_p_multi(mat, [rhs], p)
    return res[0] if res is not None else None


def _select_independent_rows_mod_p(
    rows: Sequence[Sequence[int]],
    n_cols: int,
    p: int,
) -> list[int]:
    """Return indices of up to `n_cols` linearly independent rows mod prime `p`."""
    if n_cols >= 32 and len(rows) >= 32:
        try:
            import numpy as np

            mat_np = np.asarray([[v % p for v in row] for row in rows], dtype=np.int64)
            m = mat_np.shape[0]
            orig_idx = list(range(m))
            rank = 0
            for col in range(n_cols):
                if rank >= m:
                    break
                nz = np.flatnonzero(mat_np[rank:, col])
                if nz.size == 0:
                    continue
                piv = rank + int(nz[0])
                if piv != rank:
                    tmp = mat_np[rank, col:].copy()
                    mat_np[rank, col:] = mat_np[piv, col:]
                    mat_np[piv, col:] = tmp
                    orig_idx[rank], orig_idx[piv] = orig_idx[piv], orig_idx[rank]
                inv = pow(int(mat_np[rank, col]), p - 2, p)
                mat_np[rank, col:] = (mat_np[rank, col:] * inv) % p
                if rank + 1 < m:
                    factors = mat_np[rank + 1 :, col]
                    active = np.flatnonzero(factors)
                    if active.size:
                        idx = rank + 1 + active
                        mat_np[idx, col:] = (
                            mat_np[idx, col:] - factors[active, None] * mat_np[rank, col:][None, :]
                        ) % p
                rank += 1
                if rank == n_cols:
                    break
            return orig_idx[:rank]
        except ImportError:
            pass

    selected: list[int] = []
    echelon: list[tuple[int, list[int]]] = []
    for r_idx, raw_row in enumerate(rows):
        vec = [v % p for v in raw_row]
        for piv_col, basis_row in echelon:
            fac = vec[piv_col]
            if fac != 0:
                for j in range(piv_col, n_cols):
                    vec[j] = (vec[j] - fac * basis_row[j]) % p
        piv_col = -1
        for j in range(n_cols):
            if vec[j] != 0:
                piv_col = j
                break
        if piv_col != -1:
            inv = pow(vec[piv_col], p - 2, p)
            for j in range(piv_col, n_cols):
                vec[j] = (vec[j] * inv) % p
            echelon.append((piv_col, vec))
            selected.append(r_idx)
            if len(selected) == n_cols:
                break
    return selected


def select_independent_columns_mod_p(
    cols_sparse: Sequence[Sequence[tuple[int, int]]],
    n_rows: int,
    p: int = _CRT_PRIMES[0],
) -> list[int]:
    """Select a maximal linearly independent subset of sparse integer columns mod prime `p`."""
    if n_rows >= 32 and len(cols_sparse) >= 32:
        try:
            import numpy as np

            m_cols = len(cols_sparse)
            mat_np = np.zeros((m_cols, n_rows), dtype=np.int64)
            for c_idx, entries in enumerate(cols_sparse):
                for r, val in entries:
                    v = val % p
                    if v:
                        mat_np[c_idx, r] = v
            orig_idx = list(range(m_cols))
            rank = 0
            for col in range(n_rows):
                if rank >= m_cols:
                    break
                nz = np.flatnonzero(mat_np[rank:, col])
                if nz.size == 0:
                    continue
                piv = rank + int(nz[0])
                if piv != rank:
                    tmp = mat_np[rank, col:].copy()
                    mat_np[rank, col:] = mat_np[piv, col:]
                    mat_np[piv, col:] = tmp
                    orig_idx[rank], orig_idx[piv] = orig_idx[piv], orig_idx[rank]
                inv = pow(int(mat_np[rank, col]), p - 2, p)
                mat_np[rank, col:] = (mat_np[rank, col:] * inv) % p
                if rank + 1 < m_cols:
                    factors = mat_np[rank + 1 :, col]
                    active = np.flatnonzero(factors)
                    if active.size:
                        idx = rank + 1 + active
                        mat_np[idx, col:] = (
                            mat_np[idx, col:] - factors[active, None] * mat_np[rank, col:][None, :]
                        ) % p
                rank += 1
                if rank == n_rows:
                    break
            return orig_idx[:rank]
        except ImportError:
            pass

    selected: list[int] = []
    echelon: list[tuple[int, dict[int, int]]] = []
    for c_idx, entries in enumerate(cols_sparse):
        vec: dict[int, int] = {}
        for r, val in entries:
            v = val % p
            if v:
                vec[r] = v
        for piv_row, basis_col in echelon:
            fac = vec.get(piv_row, 0)
            if fac != 0:
                for r, bv in basis_col.items():
                    nv = (vec.get(r, 0) - fac * bv) % p
                    if nv:
                        vec[r] = nv
                    elif r in vec:
                        del vec[r]
        if vec:
            piv_row = min(vec.keys())
            inv = pow(vec[piv_row], p - 2, p)
            norm_vec = {r: (v * inv) % p for r, v in vec.items()}
            echelon.append((piv_row, norm_vec))
            selected.append(c_idx)
            if len(selected) == n_rows:
                break
    return selected


def exact_rational_solve_crt_multi(
    matrix_rows: Sequence[Sequence[int]],
    rhs_specs: Sequence[tuple[Sequence[int], int]],
    *,
    max_primes: int = 24,
) -> list[list[Fraction]] | None:
    """Solve `M x_c = rhs_num_c / rhs_den_c` for multiple RHS simultaneously in `Q` via CRT + Wang."""
    m = len(matrix_rows)
    if m == 0 or not rhs_specs:
        return None
    r = len(matrix_rows[0])
    if r == 0 or m < r:
        return None
    k_rhs = len(rhs_specs)
    for rhs_num, rhs_den in rhs_specs:
        if len(rhs_num) != m or rhs_den < 1:
            return None

    row_subset = _select_independent_rows_mod_p(matrix_rows, r, _CRT_PRIMES[0])
    if len(row_subset) < r:
        return None
    sub_mat = [matrix_rows[i] for i in row_subset]
    sub_rhs_cols = [[rhs_num[i] for i in row_subset] for rhs_num, _ in rhs_specs]
    sparse_rows = [
        [(j, v) for j, v in enumerate(row) if v != 0]
        for row in matrix_rows
    ]
    rhs_fracs_all = [[Fraction(v, rhs_den) for v in rhs_num] for rhs_num, rhs_den in rhs_specs]

    mod_prod = 1
    acc = [[0] * r for _ in range(k_rhs)]
    solved: list[list[Fraction] | None] = [
        ([Fraction(0)] * r if all(v == 0 for v in rhs_num) else None)
        for rhs_num, _ in rhs_specs
    ]
    if all(s is not None for s in solved):
        return [s for s in solved if s is not None]

    used_primes = 0
    for prime in _CRT_PRIMES:
        if used_primes >= max_primes:
            break
        sol_p_all = _solve_square_mod_p_multi(sub_mat, sub_rhs_cols, prime)
        if sol_p_all is None:
            continue
        if used_primes == 0:
            acc = [list(col) for col in sol_p_all]
            mod_prod = prime
        else:
            inv_m = pow(mod_prod % prime, prime - 2, prime)
            for c_i in range(k_rhs):
                if solved[c_i] is not None:
                    continue
                sp_c = sol_p_all[c_i]
                ac_c = acc[c_i]
                for j in range(r):
                    delta = ((sp_c[j] - ac_c[j]) % prime) * inv_m % prime
                    ac_c[j] = ac_c[j] + mod_prod * delta
            mod_prod *= prime
        used_primes += 1

        if used_primes in (1, 2, 3, 4, 6, 8, 12, 16, 20, max_primes):
            for c_i in range(k_rhs):
                if solved[c_i] is not None:
                    continue
                _, rhs_den = rhs_specs[c_i]
                ac_c = acc[c_i]
                cand: list[Fraction] = []
                ok = True
                for j in range(r):
                    frac = wang_rational_reconstruct(ac_c[j], mod_prod)
                    if frac is None:
                        ok = False
                        break
                    cand.append(frac / rhs_den)
                if not ok:
                    continue
                rhs_f = rhs_fracs_all[c_i]
                all_match = True
                for i in range(m):
                    lhs = Fraction(0)
                    for j, v in sparse_rows[i]:
                        lhs += cand[j] * v
                    if lhs != rhs_f[i]:
                        all_match = False
                        break
                if all_match:
                    solved[c_i] = cand
            if all(s is not None for s in solved):
                return [s for s in solved if s is not None]
    return None


def exact_rational_solve_crt(
    matrix_rows: Sequence[Sequence[int]],
    rhs_num: Sequence[int],
    rhs_den: int = 1,
    *,
    max_primes: int = 24,
) -> list[Fraction] | None:
    """Solve `M x = rhs_num / rhs_den` EXACTLY in `Q` via multi-prime CRT + Wang reconstruction."""
    res = exact_rational_solve_crt_multi(matrix_rows, [(rhs_num, rhs_den)], max_primes=max_primes)
    return res[0] if res is not None else None


def _scale_fractions_to_ints(fracs: Sequence[Fraction]) -> tuple[list[int], int]:
    den = 1
    for f in fracs:
        den = math.lcm(den, f.denominator)
    nums = [int(f * den) for f in fracs]
    g = den
    for v in nums:
        if v != 0:
            g = math.gcd(g, abs(v))
    return [v // g for v in nums], den // g


# ---------------------------------------------------------------------------
# Pure-Stdlib Exact Stabilizer-Polytope Symmetry Auto-Detection (Finder Only)
# ---------------------------------------------------------------------------


def _single_qubit_clifford_actions() -> list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]]:
    """Return all 24 chiral single-qubit Clifford actions `(img_d, sgn_d)` on `{I=0, X=1, Y=2, Z=3}`."""
    perms = (
        ((1, 2, 3), 1),
        ((2, 3, 1), 1),
        ((3, 1, 2), 1),
        ((1, 3, 2), -1),
        ((2, 1, 3), -1),
        ((3, 2, 1), -1),
    )
    out: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for p, parity in perms:
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    if parity * sx * sy * sz == 1:
                        out.append(((0, p[0], p[1], p[2]), (1, sx, sy, sz)))
    return out


@dataclass(frozen=True)
class OrbitCompression:
    """Signed Pauli orbit compression induced by exact stabilizer-polytope symmetries of `target`."""

    n_qubits: int
    dim: int
    d_orb: int
    orbit_of: tuple[int, ...]  # length dim, -1 for zero-forced indices
    sign_of: tuple[int, ...]   # length dim, +1/-1 for surviving indices, 0 for zero-forced
    orbits: tuple[tuple[tuple[int, int], ...], ...]  # each orbit: ((pauli_idx, rel_sign), ...)
    generator_count: int
    generators: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()


def detect_target_pauli_symmetries(
    target: Sequence[QuadRat],
    n_qubits: int,
) -> OrbitCompression:
    """Detect exact stabilizer-preserving Pauli symmetries of `target` and build signed orbits.

    Tests ONLY certified automorphisms of the n-qubit stabilizer polytope:
      - Qubit permutations pi in S_n;
      - Single-qubit Clifford gates c in C_1 on each individual qubit q;
      - Diagonal Clifford gates c^{\\otimes n} for c in C_1;
      - Global complex conjugation / transpose T^{\\otimes n} (flips Y parity).
    """
    dim = 1 << (2 * n_qubits)
    digits_table = [
        tuple((idx >> (2 * (n_qubits - 1 - q))) & 3 for q in range(n_qubits))
        for idx in range(dim)
    ]

    def _preserves(perm: Sequence[int], sgn: Sequence[int]) -> bool:
        for k in range(dim):
            tk = target[k]
            tp = target[perm[k]]
            if sgn[k] == 1:
                if tp != tk:
                    return False
            else:
                if tp != -tk:
                    return False
        return True

    generators: list[tuple[list[int], list[int]]] = []

    # 1. Qubit permutations in S_n
    for perm_q in itertools.permutations(range(n_qubits)):
        if perm_q == tuple(range(n_qubits)):
            continue
        p_map = [0] * dim
        s_map = [1] * dim
        for k, digs in enumerate(digits_table):
            val = 0
            for q in range(n_qubits):
                val = (val << 2) | digs[perm_q[q]]
            p_map[k] = val
        if _preserves(p_map, s_map):
            generators.append((p_map, s_map))

    # 2. Single-qubit Cliffords on individual qubits & diagonally across all qubits
    c1_actions = _single_qubit_clifford_actions()
    for img_d, sgn_d in c1_actions:
        if img_d == (0, 1, 2, 3) and sgn_d == (1, 1, 1, 1):
            continue
        # Single-qubit action on qubit q
        for q in range(n_qubits):
            shift = 2 * (n_qubits - 1 - q)
            clear_mask = ~(3 << shift)
            p_map = [0] * dim
            s_map = [1] * dim
            for k, digs in enumerate(digits_table):
                dq = digs[q]
                p_map[k] = (k & clear_mask) | (img_d[dq] << shift)
                s_map[k] = sgn_d[dq]
            if _preserves(p_map, s_map):
                generators.append((p_map, s_map))
        # Diagonal action c^{\otimes n}
        p_map_d = [0] * dim
        s_map_d = [1] * dim
        for k, digs in enumerate(digits_table):
            val = 0
            sg = 1
            for dq in digs:
                val = (val << 2) | img_d[dq]
                sg *= sgn_d[dq]
            p_map_d[k] = val
            s_map_d[k] = sg
        if _preserves(p_map_d, s_map_d):
            generators.append((p_map_d, s_map_d))

    # 3. Global transpose T^{\otimes n}: P -> P^T = (-1)^{#Y(P)} P
    p_tr = list(range(dim))
    s_tr = [-1 if (digs.count(2) & 1) else 1 for digs in digits_table]
    if _preserves(p_tr, s_tr):
        generators.append((p_tr, s_tr))

    # Build signed orbits via BFS over (idx, sign)
    visited = [False] * dim
    orbit_of = [-1] * dim
    sign_of = [0] * dim
    orbits_list: list[tuple[tuple[int, int], ...]] = []

    for start in range(dim):
        if visited[start]:
            continue
        # BFS collecting relative signs from start
        seen_sign: dict[int, int] = {start: 1}
        zero_forced = False
        queue: deque[tuple[int, int]] = deque([(start, 1)])
        while queue:
            cur, cur_s = queue.popleft()
            for p_map, s_map in generators:
                nxt = p_map[cur]
                nxt_s = cur_s * s_map[cur]
                prev_s = seen_sign.get(nxt)
                if prev_s is None:
                    seen_sign[nxt] = nxt_s
                    queue.append((nxt, nxt_s))
                elif prev_s != nxt_s:
                    zero_forced = True
        for node in seen_sign:
            visited[node] = True
        if zero_forced:
            continue
        orb_id = len(orbits_list)
        entries = tuple(sorted(seen_sign.items()))
        for node, rel_s in entries:
            orbit_of[node] = orb_id
            sign_of[node] = rel_s
        orbits_list.append(entries)

    return OrbitCompression(
        n_qubits=n_qubits,
        dim=dim,
        d_orb=len(orbits_list),
        orbit_of=tuple(orbit_of),
        sign_of=tuple(sign_of),
        orbits=tuple(orbits_list),
        generator_count=len(generators),
        generators=tuple((tuple(p), tuple(s)) for p, s in generators),
    )


# ---------------------------------------------------------------------------
# Stabilizer Table Builder & GPU/CPU Batched WHT Pricing (Lazy NumPy/Torch/SciPy)
# ---------------------------------------------------------------------------


def _bits_to_pauli_str(bits: int, n: int) -> str:
    chars = []
    for q in range(n - 1, -1, -1):
        x = (bits >> (n + q)) & 1
        z = (bits >> q) & 1
        chars.append("X" if (x, z) == (1, 0) else "Y" if (x, z) == (1, 1) else "Z" if (x, z) == (0, 1) else "I")
    return "".join(chars)


def _iter_lagrangian_tables(n: int) -> Iterator[tuple[list[int], list[int], list[int]]]:
    """Yield `(gens_bits, pauli_indices, canonical_signs)` for every canonical Lagrangian subspace."""
    size = 1 << n
    mask_n = size - 1
    bits_to_idx = [bits_to_full_pauli_index(b, n) for b in range(1 << (2 * n))]
    lsb_idx = [(m & -m).bit_length() - 1 if m else 0 for m in range(size)]
    for k in range(n + 1):
        num_sym_bits = k * (k + 1) // 2
        pair_pos = [(a, b) for a in range(k) for b in range(a, k)]
        if k == 0:
            rref_iter: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = [
                ((), tuple(range(n)), ())
            ]
        else:
            rref_iter = []
            for pivots in itertools.combinations(range(n), k):
                piv_set = set(pivots)
                free_cols = tuple(c for c in range(n) if c not in piv_set)
                row_opts = []
                for a in range(k):
                    fcols = [j for j in free_cols if j > pivots[a]]
                    opts = []
                    for bm in range(1 << len(fcols)):
                        r = 1 << pivots[a]
                        for ii, col in enumerate(fcols):
                            if (bm >> ii) & 1:
                                r |= 1 << col
                        opts.append(r)
                    row_opts.append(opts)
                for rows in itertools.product(*row_opts):
                    rref_iter.append((pivots, free_cols, rows))
        for pivots, free_cols, x_rows in rref_iter:
            z_perp: list[int] = []
            for j in free_cols:
                zp = 1 << j
                for a in range(k):
                    if (x_rows[a] >> j) & 1:
                        zp |= 1 << pivots[a]
                z_perp.append(zp)
            for s_bits in range(1 << num_sym_bits):
                z_rows = [0] * k
                for bit_i, (a, b) in enumerate(pair_pos):
                    if (s_bits >> bit_i) & 1:
                        z_rows[a] |= 1 << pivots[b]
                        if a != b:
                            z_rows[b] |= 1 << pivots[a]
                gens = [(x_rows[a] << n) | z_rows[a] for a in range(k)] + z_perp
                elem_bits = [0] * size
                elem_sign = [1] * size
                for m in range(1, size):
                    i = lsb_idx[m]
                    prev = m ^ (1 << i)
                    a_b = elem_bits[prev]
                    b_b = gens[i]
                    ax, az = a_b >> n, a_b & mask_n
                    bx, bz = b_b >> n, b_b & mask_n
                    nax, naz = mask_n ^ ax, mask_n ^ az
                    nbx, nbz = mask_n ^ bx, mask_n ^ bz
                    plus1 = (ax & naz & bx & bz) | (ax & az & nbx & bz) | (nax & az & bx & nbz)
                    minus1 = (ax & az & bx & nbz) | (nax & az & bx & bz) | (ax & naz & nbx & bz)
                    ph = (plus1.bit_count() - minus1.bit_count()) & 3
                    elem_bits[m] = a_b ^ b_b
                    elem_sign[m] = elem_sign[prev] if ph == 0 else -elem_sign[prev]
                yield gens, [bits_to_idx[eb] for eb in elem_bits], elem_sign


def _state_signed_gens(gens_bits: Sequence[int], sign_mask: int, n: int) -> list[str]:
    return [
        ("-" if ((sign_mask >> i) & 1) else "+") + _bits_to_pauli_str(gens_bits[i], n)
        for i in range(n)
    ]


def _state_sparse_col(p_idx: Sequence[int], c_sgn: Sequence[int], sign_mask: int) -> list[tuple[int, int]]:
    return [
        (p_idx[m], -c_sgn[m] if ((m & sign_mask).bit_count() & 1) else c_sgn[m])
        for m in range(len(p_idx))
    ]


def _exact_int_wht_max(
    y_num: Sequence[int],
    p_indices_table: Sequence[Sequence[int]],
    c_signs_table: Sequence[Sequence[int]],
    n: int,
) -> tuple[int, int, int]:
    size = 1 << n
    max_abs = -1
    best_sub = -1
    best_mask = 0
    for sub_idx, (p_idx, c_sgn) in enumerate(zip(p_indices_table, c_signs_table)):
        u = [y_num[p] if s == 1 else -y_num[p] for p, s in zip(p_idx, c_sgn)]
        step = 1
        while step < size:
            stride = step << 1
            for base in range(0, size, stride):
                end = base + step
                for off in range(base, end):
                    a = u[off]
                    b = u[off + step]
                    u[off] = a + b
                    u[off + step] = a - b
            step = stride
        for mask, val in enumerate(u):
            av = val if val >= 0 else -val
            if av > max_abs:
                max_abs = av
                best_sub = sub_idx
                best_mask = mask
    return max_abs, best_sub, best_mask


def build_solver_tables(n: int, device: Any) -> dict[str, Any]:
    """Build GPU/CPU vectorized Lagrangian tables for `n in 1..5`."""
    import numpy as np
    import torch

    size = 1 << n
    gens_list: list[list[int]] = []
    pidx_list: list[list[int]] = []
    csgn_list: list[list[int]] = []
    for g, p, s in _iter_lagrangian_tables(n):
        gens_list.append(g)
        pidx_list.append(p)
        csgn_list.append(s)
    wht_signs = np.empty((size, size), dtype=np.int8)
    for sm in range(size):
        for m in range(size):
            wht_signs[sm, m] = -1 if ((m & sm).bit_count() & 1) else 1
    pidx_t = torch.tensor(pidx_list, dtype=torch.int64, device=device)
    csgn_t = torch.tensor(csgn_list, dtype=torch.float64, device=device)
    csgn_i64 = torch.tensor(csgn_list, dtype=torch.int64, device=device)
    return {
        "n": n,
        "M": len(gens_list),
        "gens": gens_list,
        "pidx_cpu": pidx_list,
        "csgn_cpu": csgn_list,
        "pidx_gpu": pidx_t,
        "csgn_gpu": csgn_t,
        "csgn_i64": csgn_i64,
        "np_pidx": np.asarray(pidx_list, dtype=np.int32),
        "np_csgn": np.asarray(csgn_list, dtype=np.int8),
        "wht_signs": wht_signs,
    }


def _gpu_wht_fp64(y_np: Any, tbl: dict[str, Any], device: Any) -> Any:
    import torch

    n = tbl["n"]
    m_sub = tbl["M"]
    size = 1 << n
    y_gpu = torch.as_tensor(y_np, dtype=torch.float64, device=device)
    u = y_gpu[tbl["pidx_gpu"]] * tbl["csgn_gpu"]
    for step in range(n):
        s = 1 << step
        u = u.view(m_sub, -1, 2, s)
        a = u[:, :, 0, :]
        b = u[:, :, 1, :]
        u = torch.stack((a + b, a - b), dim=2).reshape(m_sub, size)
    return u


def _gpu_wht_exact_i64(y_num: Sequence[int], tbl: dict[str, Any], device: Any) -> Any | None:
    """Return full `(M, 2^n)` int64 tensor of exact dots when `sum(|y_num|) < 2^61`; else None."""
    import torch

    if sum(abs(v) for v in y_num) >= (1 << 61):
        return None
    n = tbl["n"]
    m_sub = tbl["M"]
    size = 1 << n
    y_gpu = torch.tensor(list(y_num), dtype=torch.int64, device=device)
    u = y_gpu[tbl["pidx_gpu"]] * tbl["csgn_i64"]
    for step in range(n):
        s = 1 << step
        u = u.view(m_sub, -1, 2, s)
        a = u[:, :, 0, :]
        b = u[:, :, 1, :]
        u = torch.stack((a + b, a - b), dim=2).reshape(m_sub, size)
    return u


def _exact_max_abs_dot(y_num: Sequence[int], tbl: dict[str, Any], device: Any) -> tuple[int, int, int]:
    import torch

    u_i64 = _gpu_wht_exact_i64(y_num, tbl, device)
    if u_i64 is not None:
        size = 1 << tbl["n"]
        abs_u = u_i64.abs()
        flat_idx = int(torch.argmax(abs_u).item())
        sub_i = flat_idx // size
        sm = flat_idx % size
        return int(abs_u[sub_i, sm].item()), sub_i, sm
    return _exact_int_wht_max(y_num, tbl["pidx_cpu"], tbl["csgn_cpu"], tbl["n"])


def _lift_orb_vec_fp64(y_orb: Any, comp: OrbitCompression) -> Any:
    import numpy as np

    y_full = np.zeros(comp.dim, dtype=np.float64)
    for r, entries in enumerate(comp.orbits):
        val = float(y_orb[r])
        if val != 0.0:
            for k, rel_s in entries:
                y_full[k] = val if rel_s == 1 else -val
    return y_full


def _lift_orb_vec_frac(y_orb: Sequence[Fraction], comp: OrbitCompression) -> tuple[list[int], int]:
    full = [Fraction(0)] * comp.dim
    for r, entries in enumerate(comp.orbits):
        val = y_orb[r]
        if val != 0:
            for k, rel_s in entries:
                full[k] = val if rel_s == 1 else -val
    return _scale_fractions_to_ints(full)


def _orb_row_int(
    sub_i: int,
    sm: int,
    tbl: dict[str, Any],
    comp: OrbitCompression,
) -> list[int]:
    row = [0] * comp.d_orb
    orbit_of = comp.orbit_of
    sign_of = comp.sign_of
    for p_i, sgn in _state_sparse_col(tbl["pidx_cpu"][sub_i], tbl["csgn_cpu"][sub_i], sm):
        orb = orbit_of[p_i]
        if orb >= 0:
            row[orb] += sgn * sign_of[p_i]
    return row


def _build_orb_csc_matrix(
    keys: Sequence[tuple[int, int]],
    tbl: dict[str, Any],
    comp: OrbitCompression,
    *,
    orb_of_np: Any,
    sign_of_np: Any,
    split_pm: bool = True,
    add_slacks: bool = True,
) -> Any:
    """Vectorized CSC matrix assembly for `keys` projected onto `comp.d_orb` signed orbits."""
    import numpy as np
    import scipy.sparse as sp

    m_act = len(keys)
    size = 1 << tbl["n"]
    d_orb = comp.d_orb
    if m_act > 0:
        sub_arr = np.fromiter((k[0] for k in keys), dtype=np.int32, count=m_act)
        sm_arr = np.fromiter((k[1] for k in keys), dtype=np.int32, count=m_act)
        p_mat = tbl["np_pidx"][sub_arr]
        s_mat = tbl["np_csgn"][sub_arr] * tbl["wht_signs"][sm_arr]
        o_mat = orb_of_np[p_mat]
        v_mat = (s_mat * sign_of_np[p_mat]).astype(np.float64)
        valid = o_mat >= 0
        c_idx = np.broadcast_to(np.arange(m_act, dtype=np.int32)[:, None], (m_act, size))
        rows_base = o_mat[valid]
        cols_base = c_idx[valid]
        data_base = v_mat[valid]
    else:
        rows_base = np.empty(0, dtype=np.int32)
        cols_base = np.empty(0, dtype=np.int32)
        data_base = np.empty(0, dtype=np.float64)

    if split_pm:
        rows_list = [rows_base, rows_base]
        cols_list = [2 * cols_base, 2 * cols_base + 1]
        data_list = [data_base, -data_base]
        s_base = 2 * m_act
    else:
        rows_list = [rows_base]
        cols_list = [cols_base]
        data_list = [data_base]
        s_base = m_act

    if add_slacks:
        idx_d = np.arange(d_orb, dtype=np.int32)
        rows_list.extend([idx_d, idx_d])
        cols_list.extend([s_base + 2 * idx_d, s_base + 2 * idx_d + 1])
        data_list.extend([np.ones(d_orb, dtype=np.float64), -np.ones(d_orb, dtype=np.float64)])
        n_vars = s_base + 2 * d_orb
    else:
        n_vars = s_base

    rows_all = np.concatenate(rows_list)
    cols_all = np.concatenate(cols_list)
    data_all = np.concatenate(data_list)
    mat = sp.csc_matrix((data_all, (rows_all, cols_all)), shape=(d_orb, n_vars))
    mat.sum_duplicates()
    return mat


def _build_full_signed_csc_matrix(
    keys: Sequence[tuple[int, int]],
    signs: Sequence[int],
    tbl: dict[str, Any],
    *,
    add_slacks: bool = True,
) -> Any:
    """Vectorized CSC matrix assembly in full `4^n` space with signed columns `sigma_j * s_j`."""
    import numpy as np
    import scipy.sparse as sp

    n = tbl["n"]
    dim = 1 << (2 * n)
    size = 1 << n
    m_act = len(keys)
    sub_arr = np.fromiter((k[0] for k in keys), dtype=np.int32, count=m_act)
    sm_arr = np.fromiter((k[1] for k in keys), dtype=np.int32, count=m_act)
    sg_arr = np.asarray(signs, dtype=np.int8)
    p_mat = tbl["np_pidx"][sub_arr]
    s_mat = (tbl["np_csgn"][sub_arr] * tbl["wht_signs"][sm_arr] * sg_arr[:, None]).astype(np.float64)
    c_idx = np.broadcast_to(np.arange(m_act, dtype=np.int32)[:, None], (m_act, size))
    rows_list = [p_mat.reshape(-1)]
    cols_list = [c_idx.reshape(-1)]
    data_list = [s_mat.reshape(-1)]
    if add_slacks:
        idx_d = np.arange(dim, dtype=np.int32)
        rows_list.extend([idx_d, idx_d])
        cols_list.extend([m_act + 2 * idx_d, m_act + 2 * idx_d + 1])
        data_list.extend([np.ones(dim, dtype=np.float64), -np.ones(dim, dtype=np.float64)])
        n_vars = m_act + 2 * dim
    else:
        n_vars = m_act
    return sp.csc_matrix(
        (np.concatenate(data_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(dim, n_vars),
    )


def _polish_dual_orb_exact(
    y_orb_fp64: Any,
    primal_orb_keys: Sequence[tuple[int, int]],
    primal_orb_signs: Sequence[int],
    tbl: dict[str, Any],
    comp: OrbitCompression,
    device: Any,
) -> tuple[list[int], int, bool]:
    """Polish compressed `d_orb` dual into an EXHAUSTIVELY VERIFIED exact rational dual `(y_num, y_den, zg)`."""
    import numpy as np
    from scipy.optimize import linprog
    import scipy.sparse as sp
    import torch

    n = tbl["n"]
    size = 1 << n
    d_orb = comp.d_orb
    pidx_cpu = tbl["pidx_cpu"]
    csgn_cpu = tbl["csgn_cpu"]

    def _verify_candidate(y_orb_fracs: Sequence[Fraction]) -> tuple[list[int], int, int, int, int]:
        y_n, y_d = _lift_orb_vec_frac(y_orb_fracs, comp)
        m_abs, v_sub, v_sm = _exact_max_abs_dot(y_n, tbl, device)
        return y_n, y_d, m_abs, v_sub, v_sm

    # Deduplicate primal rows in orbit space (multiple states can share the same orbit projection)
    seen_rows: set[tuple[int, ...]] = set()
    s_rows_dense: list[list[int]] = []
    s_signs: list[int] = []
    for key, sg in zip(primal_orb_keys, primal_orb_signs):
        row = _orb_row_int(key[0], key[1], tbl, comp)
        rt = tuple(row)
        if rt not in seen_rows:
            seen_rows.add(rt)
            s_rows_dense.append(row)
            s_signs.append(int(sg))
    # Keep only a maximal linearly independent subset of primal equality rows
    if s_rows_dense:
        indep_r = _select_independent_rows_mod_p(s_rows_dense, d_orb, _CRT_PRIMES[0])
        s_rows_dense = [s_rows_dense[i] for i in indep_r]
        s_signs = [s_signs[i] for i in indep_r]
    r_s = len(s_rows_dense)

    # Collect near-tight states from GPU FP64 WHT
    y_full_fp = _lift_orb_vec_fp64(y_orb_fp64, comp)
    u_fp = _gpu_wht_fp64(y_full_fp, tbl, device)
    abs_u = u_fp.abs().reshape(-1)
    k_near = min(4096, abs_u.numel())
    _, top_flat = torch.topk(abs_u, k=k_near)
    near_rows: list[list[int]] = []
    near_signs_fp: list[int] = []
    near_abs_fp: list[float] = []
    near_seen: set[tuple[int, ...]] = set(seen_rows)
    u_cpu = u_fp.cpu().numpy()
    for fi in top_flat.cpu().tolist():
        sub_i, sm = fi // size, fi % size
        row = _orb_row_int(sub_i, sm, tbl, comp)
        rt = tuple(row)
        if rt not in near_seen:
            near_seen.add(rt)
            val = float(u_cpu[sub_i, sm])
            near_rows.append(row)
            near_signs_fp.append(1 if val >= 0.0 else -1)
            near_abs_fp.append(abs(val))

    # Attempt 1: Exact square extreme-vertex CRT solve in d_orb space!
    cand_rows = [list(r) for r in s_rows_dense]
    cand_signs = list(s_signs)
    for row, sg, aval in zip(near_rows, near_signs_fp, near_abs_fp):
        if abs(aval - 1.0) <= 1e-6:
            cand_rows.append(row)
            cand_signs.append(sg)
    if len(cand_rows) >= d_orb:
        sel = _select_independent_rows_mod_p(cand_rows, d_orb, _CRT_PRIMES[0])
        if len(sel) == d_orb:
            m_sq = [cand_rows[i] for i in sel]
            s_sq = [cand_signs[i] for i in sel]
            y_ext = exact_rational_solve_crt(m_sq, s_sq, 1)
            if y_ext is not None:
                y_n, y_d, m_abs, _, _ = _verify_candidate(y_ext)
                if m_abs <= y_d:
                    return y_n, y_d, True

    # Attempt 2: Min-L1 Sparse Dual LP + Chebyshev Center on Optimal Face + Common-Denominator Rounding!
    if 0 < r_s <= d_orb:
        s_cols_sparse: list[list[tuple[int, int]]] = [[] for _ in range(d_orb)]
        for i in range(r_s):
            for j in range(d_orb):
                if s_rows_dense[i][j] != 0:
                    s_cols_sparse[j].append((i, s_rows_dense[i][j]))
        piv_cols = select_independent_columns_mod_p(s_cols_sparse, r_s)
        piv_set = set(piv_cols)
        free_cols = [j for j in range(d_orb) if j not in piv_set]
        sub_piv_mat = [[s_rows_dense[i][j] for j in piv_cols] for i in range(r_s)]

        if len(piv_cols) == r_s:
            if not free_cols:
                y_piv = exact_rational_solve_crt(sub_piv_mat, s_signs, 1)
                if y_piv is not None:
                    y_full_orb = [Fraction(0)] * d_orb
                    for pi, cj in enumerate(piv_cols):
                        y_full_orb[cj] = y_piv[pi]
                    y_n, y_d, m_abs, _, _ = _verify_candidate(y_full_orb)
                    if m_abs <= y_d:
                        return y_n, y_d, True
            else:
                smooth_dens = (
                    1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 30, 32, 36,
                    45, 48, 60, 72, 90, 120, 180, 240, 360, 720, 1440, 2520, 5040, 10080,
                )
                work_near = list(near_rows[:2500])
                a_eq_base = sp.csc_matrix(np.asarray(s_rows_dense, dtype=np.float64))
                b_eq = np.asarray(s_signs, dtype=np.float64)

                for _round in range(10):
                    n_near = len(work_near)
                    near_mat = (
                        np.asarray(work_near, dtype=np.float64)
                        if n_near > 0
                        else np.zeros((0, d_orb), dtype=np.float64)
                    )
                    candidates_fp: list[Any] = []

                    # Candidate A: Minimum-L1 sparse optimal-face dual LP (zeros out redundant free coords!)
                    if n_near > 0:
                        a_eq_l1 = sp.hstack([a_eq_base, -a_eq_base], format="csc")
                        a_near_sp = sp.csc_matrix(near_mat)
                        a_ub_l1 = sp.vstack(
                            [
                                sp.hstack([a_near_sp, -a_near_sp], format="csc"),
                                sp.hstack([-a_near_sp, a_near_sp], format="csc"),
                            ],
                            format="csc",
                        )
                        b_ub_l1 = np.ones(2 * n_near, dtype=np.float64)
                        c_l1 = np.ones(2 * d_orb, dtype=np.float64)
                        res_l1 = linprog(
                            c_l1, A_ub=a_ub_l1, b_ub=b_ub_l1, A_eq=a_eq_l1, b_eq=b_eq,
                            bounds=(0.0, 4.0), method="highs",
                        )
                        if res_l1.success and res_l1.x is not None:
                            candidates_fp.append(res_l1.x[:d_orb] - res_l1.x[d_orb:])

                        # Candidate B: Chebyshev-centered optimal-face dual LP
                        a_eq_ch = sp.hstack([a_eq_base, sp.csc_matrix((r_s, 1))], format="csc")
                        ones_col = sp.csc_matrix(np.ones((n_near, 1), dtype=np.float64))
                        a_ub_ch = sp.vstack(
                            [
                                sp.hstack([a_near_sp, ones_col], format="csc"),
                                sp.hstack([-a_near_sp, ones_col], format="csc"),
                            ],
                            format="csc",
                        )
                        c_ch = np.zeros(d_orb + 1, dtype=np.float64)
                        c_ch[d_orb] = -1.0
                        res_ch = linprog(
                            c_ch, A_ub=a_ub_ch, b_ub=b_ub_l1, A_eq=a_eq_ch, b_eq=b_eq,
                            bounds=[(-4.0, 4.0)] * d_orb + [(0.0, 1.0)], method="highs",
                        )
                        if res_ch.success and res_ch.x is not None:
                            candidates_fp.append(res_ch.x[:d_orb])

                    if not candidates_fp:
                        candidates_fp.append(np.asarray(y_orb_fp64, dtype=np.float64))

                    best_viol_row: list[int] | None = None
                    tried_free: set[tuple[Fraction, ...]] = set()
                    for y_cand in candidates_fp:
                        cand_free_lists: list[list[Fraction]] = [
                            [Fraction(float(y_cand[j])).limit_denominator(10_000) for j in free_cols]
                        ]
                        for den_try in smooth_dens:
                            cand_free_lists.append(
                                [Fraction(round(float(y_cand[j]) * den_try), den_try) for j in free_cols]
                            )
                        for y_free in cand_free_lists:
                            ft = tuple(y_free)
                            if ft in tried_free:
                                continue
                            tried_free.add(ft)
                            rhs_f = [Fraction(s_signs[i]) for i in range(r_s)]
                            for f_i, cj in enumerate(free_cols):
                                yf = y_free[f_i]
                                if yf != 0:
                                    for i in range(r_s):
                                        v = s_rows_dense[i][cj]
                                        if v != 0:
                                            rhs_f[i] -= yf * v
                            rhs_n, rhs_d = _scale_fractions_to_ints(rhs_f)
                            y_piv = exact_rational_solve_crt(sub_piv_mat, rhs_n, rhs_d)
                            if y_piv is None:
                                continue
                            y_orb_f = [Fraction(0)] * d_orb
                            for f_i, cj in enumerate(free_cols):
                                y_orb_f[cj] = y_free[f_i]
                            for p_i, cj in enumerate(piv_cols):
                                y_orb_f[cj] = y_piv[p_i]
                            y_n, y_d, m_abs, v_sub, v_sm = _verify_candidate(y_orb_f)
                            if m_abs <= y_d:
                                return y_n, y_d, True
                            if best_viol_row is None:
                                best_viol_row = _orb_row_int(v_sub, v_sm, tbl, comp)
                    if best_viol_row is not None and tuple(best_viol_row) not in near_seen:
                        near_seen.add(tuple(best_viol_row))
                        work_near.insert(0, best_viol_row)
                    else:
                        break

    # Attempt 3: Guaranteed fail-safe exact rational scaling
    y_rat = [Fraction(float(v)).limit_denominator(10_000_000) for v in y_orb_fp64]
    y_n, y_d = _lift_orb_vec_frac(y_rat, comp)
    m_abs, _, _ = _exact_max_abs_dot(y_n, tbl, device)
    y_d_feas = max(y_d, m_abs)
    g = y_d_feas
    for v in y_n:
        if v != 0:
            g = math.gcd(g, abs(v))
    return [v // g for v in y_n], y_d_feas // g, False


def _solve_primal_exact_on_keys(
    support_keys: Sequence[tuple[int, int]],
    target: Sequence[QuadRat],
    tbl: dict[str, Any],
    *,
    required_signs: Sequence[int] | None = None,
) -> tuple[list[tuple[int, int]], list[QuadRat]] | None:
    """Solve `A_S w_S = target` EXACTLY in `Q` or `Q(sqrt(d))` via CRT and verify exact reconstruction."""
    n = tbl["n"]
    dim = 1 << (2 * n)
    d_rad = target[0].d
    pidx_cpu = tbl["pidx_cpu"]
    csgn_cpu = tbl["csgn_cpu"]

    sparse_cols = [_state_sparse_col(pidx_cpu[s], csgn_cpu[s], sm) for s, sm in support_keys]
    indep_idx = select_independent_columns_mod_p(sparse_cols, dim)
    if not indep_idx:
        return None
    keys_ind = [support_keys[i] for i in indep_idx]
    cols_ind = [sparse_cols[i] for i in indep_idx]
    req_ind = [required_signs[i] for i in indep_idx] if required_signs is not None else None
    r = len(keys_ind)

    # Fast float64 consistency pre-check when columns were dropped (e.g. non-basic IPM interior point)
    if r < len(support_keys):
        try:
            import numpy as np

            a_chk = np.zeros((dim, r), dtype=np.float64)
            for j, col in enumerate(cols_ind):
                for row_i, sgn in col:
                    a_chk[row_i, j] = float(sgn)
            b_chk = np.asarray([t.to_float() for t in target], dtype=np.float64)
            x_ls, *_ = np.linalg.lstsq(a_chk, b_chk, rcond=None)
            if float(np.max(np.abs(a_chk @ x_ls - b_chk))) > 1e-6:
                return None
        except ImportError:
            pass

    mat_rows = [[0] * r for _ in range(dim)]
    for j, col in enumerate(cols_ind):
        for row_i, sgn in col:
            mat_rows[row_i][j] = sgn

    a_nums, a_den = _scale_fractions_to_ints([t.a for t in target])
    if d_rad == 1:
        x_a = exact_rational_solve_crt(mat_rows, a_nums, a_den)
        if x_a is None:
            return None
        weights = [QuadRat(xa, Fraction(0), 1) for xa in x_a]
    else:
        b_nums, b_den = _scale_fractions_to_ints([t.b for t in target])
        sol_pair = exact_rational_solve_crt_multi(mat_rows, [(a_nums, a_den), (b_nums, b_den)])
        if sol_pair is None:
            return None
        x_a, x_b = sol_pair
        weights = [QuadRat(xa, xb, d_rad) for xa, xb in zip(x_a, x_b)]

    nonzero_keys: list[tuple[int, int]] = []
    nonzero_w: list[QuadRat] = []
    recon = [QuadRat.from_int(0, d_rad)] * dim
    for idx_j, (key, col, w) in enumerate(zip(keys_ind, cols_ind, weights)):
        sg = w.sign()
        if sg == 0:
            continue
        if req_ind is not None and sg != req_ind[idx_j]:
            return None
        nonzero_keys.append(key)
        nonzero_w.append(w)
        for row_i, sgn in col:
            recon[row_i] = recon[row_i] + (w if sgn == 1 else -w)
    if any(recon[k] != target[k] for k in range(dim)):
        return None
    return nonzero_keys, nonzero_w


def _extract_tight_face_primal_exact(
    y_num: Sequence[int],
    y_den: int,
    target: Sequence[QuadRat],
    tbl: dict[str, Any],
    device: Any,
    *,
    seed_keys: Sequence[tuple[int, int]] = (),
    max_cg_iters: int = 80,
) -> tuple[list[tuple[int, int]], list[QuadRat]] | None:
    """Extract a sparse exact zero-gap primal decomposition strictly on `T(y) = {s : |Y.s| == y_den}`."""
    import numpy as np
    from scipy.optimize import linprog
    import torch

    n = tbl["n"]
    dim = 1 << (2 * n)
    size = 1 << n
    b_np = np.asarray([t.to_float() for t in target], dtype=np.float64)

    # Identify exact tight set T(y) on GPU (exact int64) or Python int fallback
    u_i64 = _gpu_wht_exact_i64(y_num, tbl, device)
    if u_i64 is not None:
        tight_mask_t = u_i64.abs() == int(y_den)
        tight_flat = torch.nonzero(tight_mask_t.reshape(-1), as_tuple=False).reshape(-1)
        if tight_flat.numel() == 0:
            return None
        tight_vals = u_i64.reshape(-1)[tight_flat]
        tight_signs_t = torch.where(tight_vals > 0, 1.0, -1.0).to(torch.float64)
        n_tight = int(tight_flat.numel())
    else:
        tight_pairs: list[tuple[int, int]] = []
        tight_s_list: list[int] = []
        for sub_idx, (p_idx, c_sgn) in enumerate(zip(tbl["pidx_cpu"], tbl["csgn_cpu"])):
            u = [y_num[p] if s == 1 else -y_num[p] for p, s in zip(p_idx, c_sgn)]
            step = 1
            while step < size:
                stride = step << 1
                for base in range(0, size, stride):
                    end = base + step
                    for off in range(base, end):
                        a = u[off]
                        b = u[off + step]
                        u[off] = a + b
                        u[off + step] = a - b
                step = stride
            for mask, val in enumerate(u):
                if val == y_den:
                    tight_pairs.append((sub_idx, mask))
                    tight_s_list.append(1)
                elif val == -y_den:
                    tight_pairs.append((sub_idx, mask))
                    tight_s_list.append(-1)
        if not tight_pairs:
            return None
        tight_flat = torch.tensor(
            [s * size + m for s, m in tight_pairs], dtype=torch.int64, device=device
        )
        tight_signs_t = torch.tensor(tight_s_list, dtype=torch.float64, device=device)
        n_tight = len(tight_pairs)

    tight_flat_cpu = tight_flat.cpu().tolist()
    tight_sign_map: dict[tuple[int, int], int] = {
        (fi // size, fi % size): (1 if sg > 0 else -1)
        for fi, sg in zip(tight_flat_cpu, tight_signs_t.cpu().tolist())
    }

    # Fast direct path when tight set fits comfortably in one HiGHS simplex/IPM+crossover solve.
    # Use a tiny deterministic tie-break objective c_pert (never all-zero!) so HiGHS crossover
    # snaps to a true basic feasible vertex (rank == |support|) instead of an interior point.
    if n_tight <= 20000:
        all_keys = list(tight_sign_map.keys())
        all_signs = [tight_sign_map[k] for k in all_keys]
        a_eq_direct = _build_full_signed_csc_matrix(all_keys, all_signs, tbl, add_slacks=False)
        for seed_mult, method_try in (
            (2654435761, "highs-ds" if n_tight <= 6000 else "highs-ipm"),
            (1597334677, "highs"),
        ):
            c_pert = np.asarray(
                [1.0 + 1e-4 * ((j * seed_mult + 17) % 1009) / 1009.0 for j in range(len(all_keys))],
                dtype=np.float64,
            )
            res_dir = linprog(c_pert, A_eq=a_eq_direct, b_eq=b_np, bounds=(0.0, None), method=method_try)
            if not res_dir.success or res_dir.x is None:
                continue
            supp_items = [
                (float(res_dir.x[j]), all_keys[j], all_signs[j])
                for j in range(len(all_keys))
                if float(res_dir.x[j]) > 1e-10
            ]
            supp_items.sort(key=lambda t: t[0], reverse=True)
            if supp_items:
                exact_primal = _solve_primal_exact_on_keys(
                    [k for _, k, _ in supp_items],
                    target,
                    tbl,
                    required_signs=[sg for _, _, sg in supp_items],
                )
                if exact_primal is not None:
                    return exact_primal
        return None

    # Build balanced initial active tight working set for very large tight faces (n_tight > 16000)
    active_keys: list[tuple[int, int]] = []
    active_signs: list[int] = []
    active_set: set[tuple[int, int]] = set()

    def _add_tight_key(key: tuple[int, int]) -> bool:
        if key in tight_sign_map and key not in active_set:
            active_set.add(key)
            active_keys.append(key)
            active_signs.append(tight_sign_map[key])
            return True
        return False

    if n_tight <= 3072:
        for key in tight_sign_map:
            _add_tight_key(key)
    else:
        for key in seed_keys:
            _add_tight_key(key)
        u_b = _gpu_wht_fp64(b_np, tbl, device).reshape(-1)[tight_flat] * tight_signs_t
        pos_mask = tight_signs_t > 0
        neg_mask = ~pos_mask
        for sub_mask in (pos_mask, neg_mask):
            locs = torch.nonzero(sub_mask, as_tuple=False).reshape(-1)
            if locs.numel() > 0:
                k_take = min(1024, int(locs.numel()))
                _, top_sub = torch.topk(u_b[locs], k=k_take)
                for loc in locs[top_sub].cpu().tolist():
                    fi = tight_flat_cpu[loc]
                    _add_tight_key((fi // size, fi % size))
        # Uniform stride sample across all of T(y) for geometric diversity
        stride = max(1, n_tight // 1024)
        for loc in range(0, n_tight, stride):
            fi = tight_flat_cpu[loc]
            _add_tight_key((fi // size, fi % size))

    x_sol = np.zeros(len(active_keys), dtype=np.float64)
    for _it in range(max_cg_iters):
        m_act = len(active_keys)
        a_eq = _build_full_signed_csc_matrix(active_keys, active_signs, tbl, add_slacks=True)
        n_vars = m_act + 2 * dim
        c_vec = np.zeros(n_vars, dtype=np.float64)
        c_vec[m_act:] = 1.0
        res = linprog(c_vec, A_eq=a_eq, b_eq=b_np, bounds=(0.0, None), method="highs")
        if not res.success or res.x is None:
            res = linprog(c_vec, A_eq=a_eq, b_eq=b_np, bounds=(0.0, None), method="highs-ds")
        if not res.success or res.x is None:
            return None
        x_sol = res.x[:m_act]
        max_slack = float(np.max(res.x[m_act:])) if dim > 0 else 0.0
        if max_slack <= 1e-11:
            break
        if n_tight <= 3072:
            break

        # Pure Phase-I pricing over T(y): c_x == 0, c_u == 1 => violating column has dot(v_dual, sigma*s) > 0
        v_raw = np.asarray(res.eqlin.marginals, dtype=np.float64)
        v_dual = -v_raw if float(np.dot(v_raw, b_np)) < 0.0 else v_raw
        dots_tight = _gpu_wht_fp64(v_dual, tbl, device).reshape(-1)[tight_flat] * tight_signs_t
        k_add = min(1536, n_tight)
        top_v, top_loc = torch.topk(dots_tight, k=k_add)
        added = 0
        for val_f, loc in zip(top_v.cpu().tolist(), top_loc.cpu().tolist()):
            if val_f <= 1e-7:
                break
            fi = tight_flat_cpu[loc]
            if _add_tight_key((fi // size, fi % size)):
                added += 1
                if added >= 1024:
                    break
        if added == 0:
            break

    # Extract basic positive support sorted descending
    supp_items = [
        (float(x_sol[j]), active_keys[j], active_signs[j])
        for j in range(min(len(active_keys), len(x_sol)))
        if float(x_sol[j]) > 1e-10
    ]
    supp_items.sort(key=lambda t: t[0], reverse=True)
    if not supp_items:
        return None
    supp_keys = [k for _, k, _ in supp_items]
    supp_signs = [sg for _, _, sg in supp_items]

    exact_primal = _solve_primal_exact_on_keys(supp_keys, target, tbl, required_signs=supp_signs)
    if exact_primal is not None:
        return exact_primal

    # Fallback retry with a deterministic slight perturbation on active costs to break basis degeneracy
    m_act = len(active_keys)
    a_eq = _build_full_signed_csc_matrix(active_keys, active_signs, tbl, add_slacks=False)
    c_pert = np.asarray([1.0 + 1e-6 * ((j * 2654435761) % 997) / 997.0 for j in range(m_act)], dtype=np.float64)
    res2 = linprog(c_pert, A_eq=a_eq, b_eq=b_np, bounds=(0.0, None), method="highs-ds")
    if res2.success and res2.x is not None:
        supp2 = [
            (float(res2.x[j]), active_keys[j], active_signs[j])
            for j in range(m_act)
            if float(res2.x[j]) > 1e-10
        ]
        supp2.sort(key=lambda t: t[0], reverse=True)
        if supp2:
            return _solve_primal_exact_on_keys(
                [k for _, k, _ in supp2], target, tbl, required_signs=[sg for _, _, sg in supp2]
            )
    return None


def _extract_orbit_averaged_primal_exact(
    p_orb_keys: Sequence[tuple[int, int]],
    target: Sequence[QuadRat],
    tbl: dict[str, Any],
    comp: OrbitCompression,
    *,
    max_total_states: int = 8000,
) -> list[tuple[list[str], QuadRat]] | None:
    """Solve compressed `d_orb` primal exactly via CRT and expand each state over its exact G-orbit.

    Because every generator in `comp.generators` is a certified stabilizer-polytope automorphism
    preserving `target`, averaging each compressed support state uniformly over its exact G-orbit
    gives an exact full-space `4^n`-D primal decomposition with identical L1 norm (and exact
    `gap == 0` whenever the compressed primal satisfies complementary slackness!).
    """
    n = tbl["n"]
    dim = 1 << (2 * n)
    d_rad = target[0].d
    d_orb = comp.d_orb

    # Deduplicate candidate keys by orbit projection and select linearly independent columns
    uniq_keys: list[tuple[int, int]] = []
    uniq_rows: list[list[int]] = []
    seen_rt: set[tuple[int, ...]] = set()
    for key in p_orb_keys:
        row = _orb_row_int(key[0], key[1], tbl, comp)
        rt = tuple(row)
        if rt not in seen_rt:
            seen_rt.add(rt)
            uniq_keys.append(key)
            uniq_rows.append(row)
    if not uniq_keys:
        return None

    sparse_cols = [
        [(r, val) for r, val in enumerate(row) if val != 0]
        for row in uniq_rows
    ]
    indep_idx = select_independent_columns_mod_p(sparse_cols, d_orb)
    if not indep_idx:
        return None
    sel_keys = [uniq_keys[i] for i in indep_idx]
    sel_rows = [uniq_rows[i] for i in indep_idx]
    r_col = len(sel_keys)

    mat_orb = [[0] * r_col for _ in range(d_orb)]
    for j, row in enumerate(sel_rows):
        for r in range(d_orb):
            mat_orb[r][j] = row[r]

    b_orb_q: list[QuadRat] = []
    for entries in comp.orbits:
        acc = QuadRat.from_int(0, d_rad)
        for k, rel_s in entries:
            acc = acc + (target[k] if rel_s == 1 else -target[k])
        b_orb_q.append(acc)

    an, ad = _scale_fractions_to_ints([q.a for q in b_orb_q])
    if d_rad == 1:
        sol_a = exact_rational_solve_crt(mat_orb, an, ad)
        if sol_a is None:
            return None
        w_orb = [QuadRat(xa, Fraction(0), 1) for xa in sol_a]
    else:
        bn, bd = _scale_fractions_to_ints([q.b for q in b_orb_q])
        sol_pair = exact_rational_solve_crt_multi(mat_orb, [(an, ad), (bn, bd)])
        if sol_pair is None:
            return None
        w_orb = [QuadRat(xa, xb, d_rad) for xa, xb in zip(sol_pair[0], sol_pair[1])]

    # Expand each nonzero compressed support state over its exact G-orbit via BFS
    idx_to_pauli_str = [_bits_to_pauli_str(full_pauli_index_to_bits(idx, n), n) for idx in range(dim)]
    generators = comp.generators
    pidx_cpu = tbl["pidx_cpu"]
    csgn_cpu = tbl["csgn_cpu"]
    gens_cpu = tbl["gens"]

    state_weights: dict[frozenset[int], QuadRat] = {}
    state_gens: dict[frozenset[int], tuple[tuple[int, int], ...]] = {}
    zero_q = QuadRat.from_int(0, d_rad)

    for (sub_i, sm), w_j in zip(sel_keys, w_orb):
        if w_j.sign() == 0:
            continue
        init_elems = _state_sparse_col(pidx_cpu[sub_i], csgn_cpu[sub_i], sm)
        init_key = frozenset((p << 1) | (1 if sg < 0 else 0) for p, sg in init_elems)
        init_g = tuple(
            (bits_to_full_pauli_index(gens_cpu[sub_i][i], n), -1 if ((sm >> i) & 1) else 1)
            for i in range(n)
        )
        orb_seen: dict[frozenset[int], tuple[tuple[int, int], ...]] = {init_key: init_g}
        q_bfs: deque[tuple[frozenset[int], tuple[tuple[int, int], ...]]] = deque([(init_key, init_g)])
        while q_bfs:
            cur_k, cur_g = q_bfs.popleft()
            for p_map, s_map in generators:
                nxt_k = frozenset(
                    (p_map[code >> 1] << 1) | ((code & 1) ^ (1 if s_map[code >> 1] < 0 else 0))
                    for code in cur_k
                )
                if nxt_k not in orb_seen:
                    nxt_g = tuple((p_map[gp], gs * s_map[gp]) for gp, gs in cur_g)
                    orb_seen[nxt_k] = nxt_g
                    if len(orb_seen) + len(state_weights) > max_total_states:
                        return None
                    q_bfs.append((nxt_k, nxt_g))
        w_each = w_j.scale_fraction(Fraction(1, len(orb_seen)))
        for st_k, st_g in orb_seen.items():
            prev_w = state_weights.get(st_k, zero_q)
            state_weights[st_k] = prev_w + w_each
            state_gens[st_k] = st_g

    # Verify exact 4^n Pauli reconstruction before returning!
    recon = [zero_q] * dim
    out: list[tuple[list[str], QuadRat]] = []
    for st_k, w in state_weights.items():
        if w.sign() == 0:
            continue
        for code in st_k:
            p_i = code >> 1
            neg = code & 1
            recon[p_i] = recon[p_i] + (-w if neg else w)
        g_strs = [("+" if gs > 0 else "-") + idx_to_pauli_str[gp] for gp, gs in state_gens[st_k]]
        out.append((g_strs, w))

    if any(recon[k] != target[k] for k in range(dim)):
        return None
    return out


def solve_state_exact(
    state_id: str,
    tbl: dict[str, Any],
    device: Any,
    *,
    max_cg_iters: int = 220,
    tol_viol: float = 1e-11,
) -> dict[str, Any]:
    """Solve & independently exact-verify one `n in 1..5` magic state using symmetry-accelerated GPU FP64 CG + CRT."""
    import numpy as np
    from scipy.optimize import linprog
    import torch

    t0 = time.perf_counter()
    entry = MAGIC_STATE_CATALOG[state_id]
    n = entry.n_qubits
    field = entry.field
    target = build_exact_state_target(state_id)
    if tbl["n"] != n:
        raise MagicSolverError(f"table n={tbl['n']} != state n={n}")

    dim = 1 << (2 * n)
    size = 1 << n
    comp = detect_target_pauli_symmetries(target, n)
    d_orb = comp.d_orb

    orb_of_np = np.asarray(comp.orbit_of, dtype=np.int32)
    sign_of_np = np.asarray(comp.sign_of, dtype=np.int8)

    # Compressed target vector b_orb[r] = sum_{k in O_r} rel_s * target[k]
    b_orb_fp = np.zeros(d_orb, dtype=np.float64)
    for r, entries in enumerate(comp.orbits):
        b_orb_fp[r] = sum(rel_s * target[k].to_float() for k, rel_s in entries)

    # Seed working set: computational basis + aligned states
    active_keys: list[tuple[int, int]] = []
    active_set: set[tuple[int, int]] = set()
    for sm in range(size):
        key = (0, sm)
        active_set.add(key)
        active_keys.append(key)

    b_full_np = np.asarray([t.to_float() for t in target], dtype=np.float64)
    y_init = np.sign(b_full_np) / float(size)
    u0 = _gpu_wht_fp64(y_init, tbl, device).abs().reshape(-1)
    k_seed = min(max(256, 4 * d_orb), u0.numel())
    _, top0 = torch.topk(u0, k=k_seed)
    for fi in top0.cpu().tolist():
        key = (fi // size, fi % size)
        if key not in active_set:
            active_set.add(key)
            active_keys.append(key)

    m_big = 1000.0
    max_viol = float("inf")
    y_orb_fp64 = np.zeros(d_orb, dtype=np.float64)
    x_signed = np.zeros(len(active_keys), dtype=np.float64)
    cg_iters = 0
    primal_obj = float("nan")

    for it in range(1, max_cg_iters + 1):
        cg_iters = it
        m_act = len(active_keys)
        a_eq = _build_orb_csc_matrix(
            active_keys, tbl, comp, orb_of_np=orb_of_np, sign_of_np=sign_of_np,
            split_pm=True, add_slacks=True,
        )
        s_base = 2 * m_act
        n_vars = s_base + 2 * d_orb
        c_vec = np.ones(n_vars, dtype=np.float64)
        c_vec[s_base:] = m_big
        res = linprog(c_vec, A_eq=a_eq, b_eq=b_orb_fp, bounds=(0.0, None), method="highs-ds")
        if not res.success or res.x is None:
            res = linprog(c_vec, A_eq=a_eq, b_eq=b_orb_fp, bounds=(0.0, None), method="highs")
        if not res.success or res.x is None:
            raise MagicSolverError(f"{state_id}: HiGHS failed at CG iter {it}: {res.message}")

        z = res.x
        x_signed = z[0:s_base:2] - z[1:s_base:2]
        max_slack = float(np.max(z[s_base:])) if d_orb > 0 else 0.0
        primal_obj = float(res.fun)
        y_raw = np.asarray(res.eqlin.marginals, dtype=np.float64)
        y_orb_fp64 = -y_raw if float(np.dot(b_orb_fp, y_raw)) < 0.0 else y_raw

        y_full_fp = _lift_orb_vec_fp64(y_orb_fp64, comp)
        u_all = _gpu_wht_fp64(y_full_fp, tbl, device).abs().reshape(-1)
        max_viol = float(u_all.max().item())
        if max_viol <= 1.0 + tol_viol and max_slack <= 1e-11:
            break

        k_add = 512 if n >= 5 else 256
        top_v, top_i = torch.topk(u_all, k=min(k_add * 2, u_all.numel()))
        added = 0
        for val_f, fi in zip(top_v.cpu().tolist(), top_i.cpu().tolist()):
            if val_f <= 1.0 + tol_viol * 0.5:
                break
            key = (fi // size, fi % size)
            if key not in active_set:
                active_set.add(key)
                active_keys.append(key)
                added += 1
                if added >= k_add:
                    break
        if added == 0 and max_slack <= 1e-11:
            break

    # Extract compressed primal support & signs
    orb_supp = [
        (abs(float(x_signed[j])), active_keys[j], 1 if float(x_signed[j]) > 0 else -1)
        for j in range(min(len(active_keys), len(x_signed)))
        if abs(float(x_signed[j])) > 1e-9
    ]
    orb_supp.sort(key=lambda item: item[0], reverse=True)
    p_orb_keys = [k for _, k, _ in orb_supp]
    p_orb_signs = [sg for _, _, sg in orb_supp]

    # Step 1: Polish dual in compressed orbit space -> exact rational dual in Q^{4^n}
    y_num, y_den, zg_dual = _polish_dual_orb_exact(
        y_orb_fp64, p_orb_keys, p_orb_signs, tbl, comp, device
    )

    # Step 2: Extract exact zero-gap primal decomposition!
    # For moderate tight sets (<= 4096) or asymmetric states, direct tight-face sparse primal gives
    # minimal support; for larger symmetric tight faces (or fallback), exact G-orbit averaging of
    # the exact compressed primal solves in <0.2s with guaranteed gap == 0!
    u_i64_check = _gpu_wht_exact_i64(y_num, tbl, device)
    n_tight_est = (
        int((u_i64_check.abs() == int(y_den)).sum().item())
        if u_i64_check is not None
        else 999_999
    )

    support_pairs: list[tuple[list[str], QuadRat]] | None = None
    if n <= 4 or n_tight_est <= 2000:
        primal_res = _extract_tight_face_primal_exact(
            y_num, y_den, target, tbl, device, seed_keys=p_orb_keys
        )
        if primal_res is not None:
            p_keys, p_weights = primal_res
            support_pairs = [
                (_state_signed_gens(tbl["gens"][sub_i], sm, n), w)
                for (sub_i, sm), w in zip(p_keys, p_weights)
            ]

    if support_pairs is None and comp.generator_count > 0:
        support_pairs = _extract_orbit_averaged_primal_exact(p_orb_keys, target, tbl, comp)

    if support_pairs is None:
        primal_res = _extract_tight_face_primal_exact(
            y_num, y_den, target, tbl, device, seed_keys=p_orb_keys
        )
        if primal_res is not None:
            p_keys, p_weights = primal_res
            support_pairs = [
                (_state_signed_gens(tbl["gens"][sub_i], sm, n), w)
                for (sub_i, sm), w in zip(p_keys, p_weights)
            ]

    if support_pairs is None and d_orb == dim:
        primal_res = _solve_primal_exact_on_keys(p_orb_keys, target, tbl)
        if primal_res is not None:
            p_keys, p_weights = primal_res
            support_pairs = [
                (_state_signed_gens(tbl["gens"][sub_i], sm, n), w)
                for (sub_i, sm), w in zip(p_keys, p_weights)
            ]

    if support_pairs is None:
        raise MagicSolverError(
            f"{state_id}: failed to extract exact primal decomposition (zg_dual={zg_dual}, y_den={y_den})"
        )

    d_rad = EXACT_FIELD_RADICANDS[field]
    zero_q = QuadRat.from_int(0, d_rad)
    upper_q = zero_q
    for _, w in support_pairs:
        upper_q = upper_q + w.abs()
    dual_dot_q = zero_q
    for k, yk in enumerate(y_num):
        if yk != 0:
            dual_dot_q = dual_dot_q + target[k].scale_int(yk)
    lower_q = dual_dot_q.abs().scale_fraction(Fraction(1, y_den))
    gap_q = upper_q - lower_q

    support_json = [
        {"gens": gens_list, "weight": w.to_json()}
        for gens_list, w in support_pairs
    ]

    cert: dict[str, Any] = {
        "schema": SCHEMA_MAGIC_EXACT_CERT,
        "kernel_authority": KERNEL_AUTHORITY,
        "cert_id": f"exact_{state_id}",
        "state_id": state_id,
        "n_qubits": n,
        "field": field,
        "target_pauli": [t.to_json() for t in target],
        "primal": {"support": support_json},
        "dual": {"y_num": [int(v) for v in y_num], "y_den": int(y_den)},
        "claimed_bounds": {
            "lower": lower_q.to_json(),
            "upper": upper_q.to_json(),
            "gap": gap_q.to_json(),
            "exact_strong_duality": (gap_q.sign() == 0),
        },
        "literature_ref": entry.literature_ref,
        "solver_meta": {
            "d_orb": d_orb,
            "symmetry_generators": comp.generator_count,
            "cg_iters": cg_iters,
            "fp64_primal_obj": round(primal_obj, 12),
            "fp64_max_viol": round(max_viol, 12),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        },
    }
    return cert


def run_local_campaign(
    state_ids: Sequence[str],
    *,
    out_bundle_path: Path,
    prefer_cuda: bool = True,
    verify_pure_stdlib: bool = True,
) -> dict[str, Any]:
    """Run local GPU/CPU exact certification across `state_ids` and write verified JSON bundle."""
    import torch

    use_cuda = bool(prefer_cuda and torch.cuda.is_available())
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda:0")
        device_label = "local-cuda-fp64"
    else:
        device = torch.device("cpu")
        device_label = "local-cpu-fp64"
    torch.set_default_dtype(torch.float64)

    table_cache: dict[int, dict[str, Any]] = {}
    certs: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    t_all = time.perf_counter()

    for sid in state_ids:
        entry = MAGIC_STATE_CATALOG[sid]
        n_q = entry.n_qubits
        if n_q not in table_cache:
            tb = time.perf_counter()
            table_cache[n_q] = build_solver_tables(n_q, device)
            print(
                f"[TABLE] n={n_q} ({table_cache[n_q]['M']} subspaces, {expected_stabilizer_count(n_q)} states) "
                f"built in {time.perf_counter() - tb:.2f}s on {device_label}",
                flush=True,
            )
        try:
            cert = solve_state_exact(sid, table_cache[n_q], device)
            cb = cert["claimed_bounds"]
            d_rad = EXACT_FIELD_RADICANDS[entry.field]
            lo_q = QuadRat.from_json(cb["lower"], entry.field)
            hi_q = QuadRat.from_json(cb["upper"], entry.field)
            gap_q = QuadRat.from_json(cb["gap"], entry.field)
            print(
                f"[SOLVED] {sid:18s} n={n_q} d_orb={cert['solver_meta']['d_orb']:4d} | "
                f"L={lo_q.pretty()} U={hi_q.pretty()} gap={gap_q.pretty()} "
                f"zg={cb['exact_strong_duality']} supp={len(cert['primal']['support']):4d} "
                f"y_den={cert['dual']['y_den']} cg={cert['solver_meta']['cg_iters']:2d} "
                f"t={cert['solver_meta']['elapsed_sec']:.2f}s",
                flush=True,
            )
            certs.append(cert)
        except Exception as exc:
            errors[sid] = str(exc)[:300]
            print(f"[ERROR]  {sid:18s}: {errors[sid]}", flush=True)

    bundle: dict[str, Any] = {
        "schema": SCHEMA_MAGIC_EXACT_BUNDLE,
        "kernel_authority": KERNEL_AUTHORITY,
        "compute_cu": 0.0,
        "solver_backend": device_label,
        "reference_citations": {
            "heinrich_gross": HEINRICH_GROSS_1807_10296_TABLES["citation"],
            "howard_campbell": HOWARD_CAMPBELL_1609_07488_TABLES["citation"],
            "hamaguchi_hamada_yoshioka": HAMAGUCHI_HAMADA_YOSHIOKA_2311_01362_TABLES["citation"],
        },
        "certified_count": len(certs),
        "exact_zero_gap_count": sum(
            1 for c in certs if c["claimed_bounds"]["exact_strong_duality"] is True
        ),
        "errors": errors,
        "certificates": certs,
    }

    if verify_pure_stdlib and certs:
        tv = time.perf_counter()
        v_res = verify_exact_magic_bundle(bundle)
        comp_hg = compare_against_heinrich_gross(v_res["verified"])
        print(
            f"[PURE-STDLIB VERIFIED] {v_res['verified_count']} states "
            f"({v_res['exact_zero_gap_count']} exact zero-gap strong duality) in {time.perf_counter() - tv:.2f}s | "
            f"H&G calibrations={comp_hg['calibration_count']} beyond_H&G={comp_hg['beyond_heinrich_gross_count']}",
            flush=True,
        )

    out_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    out_bundle_path.write_text(json.dumps(bundle, separators=(",", ":")) + "\n", encoding="utf-8")
    digest = hashlib.sha256(out_bundle_path.read_bytes()).hexdigest()
    print(
        f"[WROTE] {out_bundle_path} ({out_bundle_path.stat().st_size:,} bytes, sha256={digest[:16]}...) "
        f"in {time.perf_counter() - t_all:.2f}s total",
        flush=True,
    )
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local GPU/CPU FP64 + Exact CRT 3-5 Qubit Magic-State Certificate Solver (0.00 CU)."
    )
    parser.add_argument(
        "--states",
        type=str,
        default=",".join(DEFAULT_CAMPAIGN_STATES),
        help="Comma-separated state_ids from MAGIC_STATE_CATALOG",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for verified physproof-magic-exact-bundle/v1 JSON archive",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU execution instead of local CUDA GPU",
    )
    parser.add_argument(
        "--skip-stdlib-verify",
        action="store_true",
        help="Skip final pure-stdlib exhaustive verification pass",
    )
    args = parser.parse_args(argv)
    state_ids = [s.strip() for s in args.states.split(",") if s.strip()]
    run_local_campaign(
        state_ids,
        out_bundle_path=args.out,
        prefer_cuda=not args.cpu_only,
        verify_pure_stdlib=not args.skip_stdlib_verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
