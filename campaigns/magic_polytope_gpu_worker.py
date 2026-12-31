#!/usr/bin/env python3
"""GPU-7 FP64 Column-Generation & Exact Rational / Q(sqrt(d)) Magic-State Certificate Worker.

Pure Python >= 3.10 standard library at top-level import (`dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero PII / local paths / balances / secrets). Heavy numerical
packages (`torch`, `numpy`, `scipy`) are imported lazily ONLY inside the remote Colab
FP64 GPU solver execution path (`H100 -> A100` strictly locked, `allow_tf32 = False`).

Epistemic Contract:
  A GPU solver never proves anything. On Colab FP64, this worker solves restricted
  linear programs with batched Walsh-Hadamard pricing over all `|stab(n)|` stabilizer
  states (`1,080` at n=3, `36,720` at n=4, `2,423,520` at n=5), then polishes candidate
  primal decompositions and dual witnesses into exact `int` / `Fraction` / `Q(sqrt(d))`
  certificates via multi-prime CRT + Wang rational reconstruction and checks every
  certificate with exact integer arithmetic before writing it to `R6_RESULT_PATH`.
  All emitted certificates MUST still be re-verified independently locally via
  `campaigns/magic_polytope_cert.py::verify_exact_magic_certificate`.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

KERNEL_AUTHORITY = 0
SCHEMA_MAGIC_EXACT_CERT = "physproof-magic-exact-cert/v1"
SCHEMA_MAGIC_GPU7_PILOT_RESULT = "physproof-gpu7-magic-pilot/v1"
ALLOWED_FP64_GPU_SKUS: frozenset[str] = frozenset({"h100", "a100"})
GPU7_LANE = "gpu-7"
GPU7_PILOT_MAX_CU = 9.0
GPU7_PILOT_METRIC_NAME = "pilot_certified_states_passed"
GPU7_PILOT_COMPARISON_OP = ">="
GPU7_PILOT_THRESHOLD = 7.0
GPU7_PILOT_MAX_GAP = Fraction(1, 1_000_000)
GPU7_PILOT_REF_TOL = Fraction(1, 10_000)
GPU7_PREREG_DOC = "docs/research/2026-12-30_gpu7_magic_states_pilot_prereg.md"
GPU7_PREREG_COMMIT = "aa3bdc2bef77074f6080900e98eb09078f6c6b02"

GPU7_PILOT_QUESTION = (
    "Can FP64 GPU column generation (H100 -> A100) followed by exact rational / Q(sqrt(2)) "
    "polishing produce exact primal + dual Robustness-of-Magic certificates across 3-, 4-, and "
    "5-qubit stabilizer polytopes (1,080 to 2,423,520 vertices) passing our independent "
    "zero-dependency exact checker with gap <= 1e-6, matching Heinrich & Gross (1807.10296) "
    "and Howard & Campbell (1609.07488) on all 4 calibration states, and certifying 3 new "
    "4- and 5-qubit magic states within <= 9.0 CU?"
)
GPU7_PILOT_GO_CRITERION = (
    "pilot_certified_states_passed >= 7 (all 7/7 pre-registered 3q/4q/5q states pass "
    "independent exact primal+dual verification over all |stab(n)| states with gap <= 1e-6 "
    "and <= 1e-4 literature parity on all 4 calibration states, FP64 H100/A100 lock intact, "
    "spend <= 9.0 CU, projected production suite <= 160 CU)."
)
GPU7_PILOT_STOP_CRITERION = (
    "pilot_certified_states_passed < 7, or any calibration mismatch > 1e-4, or either 5-qubit "
    "state fails exact certification within <= 9.0 CU, or projected production > 160 CU, or "
    "any FP64 lock / teardown failure."
)

PILOT_STATE_IDS: tuple[str, ...] = (
    "3q_ccz",
    "3q_hoggar",
    "4q_h_tensor4",
    "4q_cccz",
    "4q_cs_tensor2",
    "5q_h_tensor5",
    "5q_ccccz",
)

PRODUCTION_EXTRA_STATE_IDS: tuple[str, ...] = (
    "3q_w3",
    "3q_cs_tri",
    "3q_h_tensor3",
    "3q_t_tensor3",
    "4q_t_tensor4",
    "4q_choi_u2",
    "4q_w4",
    "4q_dicke_4_2",
    "4q_cs_ring4",
    "4q_ccz123_cs34",
    "4q_h_otimes_ccz",
    "5q_t_tensor5",
    "5q_cs_otimes_ccz",
    "5q_w5",
    "5q_dicke_5_2",
    "5q_ccz123_ccz345",
    "5q_cs_ring5",
    "5q_cccz1234_cs45",
)

# 32 distinct primes just below 2^30 (product > 2^950) so p^2 < 2^60 fits safely in int64 / Python int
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


class MagicWorkerError(RuntimeError):
    """Fail-closed exception raised by GPU-7 hardware lock, exact CRT solver, or verifier."""


def gpu7_pilot_registration_dict() -> dict[str, Any]:
    """Return PilotRegistration-compatible dict matching `docs/research/2026-12-30_gpu7_magic_states_pilot_prereg.md`."""
    return {
        "lane": GPU7_LANE,
        "question": GPU7_PILOT_QUESTION,
        "go_criterion": GPU7_PILOT_GO_CRITERION,
        "stop_criterion": GPU7_PILOT_STOP_CRITERION,
        "metric_name": GPU7_PILOT_METRIC_NAME,
        "comparison_op": GPU7_PILOT_COMPARISON_OP,
        "threshold": GPU7_PILOT_THRESHOLD,
        "max_pilot_cu": GPU7_PILOT_MAX_CU,
    }


def verify_fp64_gpu_hardware_lock(
    *,
    device_name: str,
    dtype_name: str,
    allow_tf32: bool,
    cuda_available: bool = True,
) -> str:
    """Fail-closed FP64 hardware lock: accepts ONLY NVIDIA H100 or A100 with float64 and TF32 off."""
    if not cuda_available:
        raise MagicWorkerError("FP64 GPU lock failed: CUDA device is not available")
    dname = str(device_name or "").strip().lower()
    if "h100" in dname:
        sku = "h100"
    elif "a100" in dname:
        sku = "a100"
    else:
        raise MagicWorkerError(
            f"FP64 GPU lock rejected non-FP64/unsupported GPU {device_name!r} (only H100/A100 allowed)"
        )
    dt_clean = str(dtype_name or "").strip().lower()
    if dt_clean not in ("float64", "torch.float64", "fp64"):
        raise MagicWorkerError(f"FP64 dtype lock rejected {dtype_name!r} (float64 required)")
    if allow_tf32 is not False:
        raise MagicWorkerError("FP64 lock rejected allow_tf32=True (must be strictly False)")
    return sku


# ---------------------------------------------------------------------------
# Pure-Stdlib Exact Multi-Prime CRT + Wang Rational Reconstruction Solver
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


def _solve_square_mod_p(
    mat: Sequence[Sequence[int]],
    rhs: Sequence[int],
    p: int,
) -> list[int] | None:
    """Exact Gaussian elimination mod prime `p` (`p < 2^30`) for a square `r x r` integer matrix."""
    r = len(mat)
    if r >= 48:
        try:
            import numpy as np

            aug_np = np.empty((r, r + 1), dtype=np.int64)
            aug_np[:, :r] = np.asarray(mat, dtype=np.int64) % p
            aug_np[:, r] = np.asarray(rhs, dtype=np.int64) % p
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
                piv_row = aug_np[col, col:]
                factors = aug_np[:, col].copy()
                factors[col] = 0
                active = np.flatnonzero(factors)
                if active.size:
                    aug_np[active, col:] = (
                        aug_np[active, col:] - factors[active, None] * piv_row[None, :]
                    ) % p
            return [int(v) for v in aug_np[:, r].tolist()]
        except ImportError:
            pass

    aug = [[(mat[i][j] % p) for j in range(r)] + [rhs[i] % p] for i in range(r)]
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
        for j in range(col, r + 1):
            piv_row[j] = (piv_row[j] * inv) % p
        for row in range(r):
            if row == col:
                continue
            factor = aug[row][col]
            if factor != 0:
                cur = aug[row]
                for j in range(col, r + 1):
                    cur[j] = (cur[j] - factor * piv_row[j]) % p
    return [aug[i][r] for i in range(r)]


def _select_independent_rows_mod_p(
    rows: Sequence[Sequence[int]],
    n_cols: int,
    p: int,
) -> list[int]:
    """Return indices of `n_cols` linearly independent rows mod prime `p` (or maximal independent subset)."""
    if n_cols >= 48 and len(rows) >= 48:
        try:
            import numpy as np

            mat_np = np.asarray(rows, dtype=np.int64) % p
            selected_np: list[int] = []
            piv_cols: list[int] = []
            basis_rows: list[Any] = []
            for r_idx in range(mat_np.shape[0]):
                vec = mat_np[r_idx].copy()
                for pcol, brow in zip(piv_cols, basis_rows):
                    fac = int(vec[pcol])
                    if fac != 0:
                        vec[pcol:] = (vec[pcol:] - fac * brow[pcol:]) % p
                nz = np.flatnonzero(vec)
                if nz.size:
                    pcol = int(nz[0])
                    inv = pow(int(vec[pcol]), p - 2, p)
                    vec[pcol:] = (vec[pcol:] * inv) % p
                    piv_cols.append(pcol)
                    basis_rows.append(vec)
                    selected_np.append(r_idx)
                    if len(selected_np) == n_cols:
                        break
            return selected_np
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


def exact_rational_solve_crt(
    matrix_rows: Sequence[Sequence[int]],
    rhs_num: Sequence[int],
    rhs_den: int = 1,
    *,
    max_primes: int = 16,
) -> list[Fraction] | None:
    """Solve `M x = rhs_num / rhs_den` EXACTLY in `Q` via multi-prime CRT + Wang reconstruction.

    Works for square OR overdetermined consistent full-column-rank integer systems (`m >= r`).
    NEVER trusts modular arithmetic: verifies `sum_j M[i][j] * x[j] == Fraction(rhs_num[i], rhs_den)`
    in exact `Fraction` arithmetic on EVERY row `0..m-1` before returning!
    """
    m = len(matrix_rows)
    if m == 0 or len(rhs_num) != m or rhs_den < 1:
        return None
    r = len(matrix_rows[0])
    if r == 0 or m < r:
        return None
    if all(v == 0 for v in rhs_num):
        return [Fraction(0)] * r

    row_subset = _select_independent_rows_mod_p(matrix_rows, r, _CRT_PRIMES[0])
    if len(row_subset) < r:
        return None
    sub_mat = [matrix_rows[i] for i in row_subset]
    sub_rhs = [rhs_num[i] for i in row_subset]

    mod_prod = 1
    acc = [0] * r
    used_primes = 0

    for prime in _CRT_PRIMES:
        if used_primes >= max_primes:
            break
        sol_p = _solve_square_mod_p(sub_mat, sub_rhs, prime)
        if sol_p is None:
            continue
        if used_primes == 0:
            acc = list(sol_p)
            mod_prod = prime
        else:
            inv_m = pow(mod_prod % prime, prime - 2, prime)
            for j in range(r):
                delta = ((sol_p[j] - acc[j]) % prime) * inv_m % prime
                acc[j] = acc[j] + mod_prod * delta
            mod_prod *= prime
        used_primes += 1

        if used_primes in (2, 4, 8, 12, 16, max_primes):
            cand: list[Fraction] = []
            ok = True
            for j in range(r):
                frac = wang_rational_reconstruct(acc[j], mod_prod)
                if frac is None:
                    ok = False
                    break
                cand.append(frac / rhs_den)
            if not ok:
                continue
            # Fail-closed exact Fraction verification over ALL m rows!
            all_match = True
            for i in range(m):
                row_i = matrix_rows[i]
                lhs = Fraction(0)
                for j in range(r):
                    v = row_i[j]
                    if v != 0:
                        lhs += cand[j] * v
                if lhs != Fraction(rhs_num[i], rhs_den):
                    all_match = False
                    break
            if all_match:
                return cand
    return None


# ---------------------------------------------------------------------------
# Self-Contained Exact Stabilizer & State Geometry (for standalone Colab run)
# ---------------------------------------------------------------------------
_STANDALONE_FIELD_RADICANDS: dict[str, int] = {"Q": 1, "Q_sqrt2": 2, "Q_sqrt3": 3}

_STANDALONE_STATE_META: dict[str, tuple[int, str, dict[str, Any] | None]] = {
    "1q_h": (1, "Q_sqrt2", {"source": "Heinrich & Gross 1807.10296v3 Fig. 7", "value": 1.41422, "tol": 1e-4, "beyond_heinrich_gross": False}),
    "1q_t": (1, "Q_sqrt3", {"source": "Heinrich & Gross 1807.10296v3 Fig. 8", "value": 1.73206, "tol": 1e-4, "beyond_heinrich_gross": False}),
    "2q_cs": (2, "Q", {"source": "Howard & Campbell 1609.07488v2 Table III", "value": 2.2, "tol": 1e-4, "beyond_heinrich_gross": True}),
    "3q_ccz": (3, "Q", {"source": "Howard & Campbell 1609.07488v2 Table III", "value": 2.55556, "tol": 1e-4, "beyond_heinrich_gross": True}),
    "3q_hoggar": (3, "Q", {"source": "Howard & Campbell 1609.07488v2 Eq. 53", "value": 3.8, "tol": 1e-4, "beyond_heinrich_gross": True}),
    "3q_w3": (3, "Q", None),
    "3q_cs_tri": (3, "Q", None),
    "3q_h_tensor3": (3, "Q_sqrt2", {"source": "Heinrich & Gross 1807.10296v3 Fig. 7", "value": 2.21896, "tol": 1e-4, "beyond_heinrich_gross": False}),
    "3q_t_tensor3": (3, "Q_sqrt3", {"source": "Heinrich & Gross 1807.10296v3 Fig. 8", "value": 3.09808, "tol": 1e-4, "beyond_heinrich_gross": False}),
    "4q_h_tensor4": (4, "Q_sqrt2", {"source": "Heinrich & Gross 1807.10296v3 Fig. 7", "value": 2.86274, "tol": 1e-4, "beyond_heinrich_gross": False}),
    "4q_t_tensor4": (4, "Q_sqrt3", {"source": "Heinrich & Gross 1807.10296v3 Fig. 8", "value": 4.33100, "tol": 1e-4, "beyond_heinrich_gross": False}),
    "4q_choi_u2": (4, "Q", {"source": "Howard & Campbell 1609.07488v2 Eq. 57", "value": 4.6, "tol": 1e-4, "beyond_heinrich_gross": True}),
    "4q_cccz": (4, "Q", None),
    "4q_cs_tensor2": (4, "Q", None),
    "4q_w4": (4, "Q", None),
    "4q_dicke_4_2": (4, "Q", None),
    "4q_cs_ring4": (4, "Q", None),
    "4q_ccz123_cs34": (4, "Q", None),
    "4q_h_otimes_ccz": (4, "Q_sqrt2", None),
    "5q_h_tensor5": (5, "Q_sqrt2", {"source": "Heinrich & Gross 1807.10296v3 Fig. 7", "value": 3.68705, "tol": 1e-4, "beyond_heinrich_gross": False}),
    "5q_t_tensor5": (5, "Q_sqrt3", {"source": "Heinrich & Gross 1807.10296v3 Fig. 8", "value": 6.04494, "tol": 1e-4, "beyond_heinrich_gross": False}),
    "5q_ccccz": (5, "Q", None),
    "5q_cs_otimes_ccz": (5, "Q", None),
    "5q_w5": (5, "Q", None),
    "5q_dicke_5_2": (5, "Q", None),
    "5q_ccz123_ccz345": (5, "Q", None),
    "5q_cs_ring5": (5, "Q", None),
    "5q_cccz1234_cs45": (5, "Q", None),
}


@dataclass(frozen=True)
class _QVal:
    a: Fraction
    b: Fraction = Fraction(0)
    d: int = 1

    def __neg__(self) -> _QVal:
        return _QVal(-self.a, -self.b, self.d)

    def __add__(self, o: _QVal) -> _QVal:
        return _QVal(self.a + o.a, self.b + o.b, self.d)

    def __sub__(self, o: _QVal) -> _QVal:
        return _QVal(self.a - o.a, self.b - o.b, self.d)

    def __mul__(self, o: _QVal) -> _QVal:
        if self.d == 1:
            return _QVal(self.a * o.a, Fraction(0), 1)
        return _QVal(self.a * o.a + self.d * self.b * o.b, self.a * o.b + self.b * o.a, self.d)

    def sign(self) -> int:
        if self.a == 0 and self.b == 0:
            return 0
        if self.d == 1 or self.b == 0:
            return 1 if self.a > 0 else -1
        if self.a >= 0 and self.b >= 0:
            return 1
        if self.a <= 0 and self.b <= 0:
            return -1
        a2 = self.a * self.a
        db2 = self.d * self.b * self.b
        return (1 if a2 > db2 else -1) if self.a > 0 else (1 if db2 > a2 else -1)

    def abs(self) -> _QVal:
        return self if self.sign() >= 0 else -self

    def to_json(self) -> list[int]:
        if self.d == 1:
            return [self.a.numerator, self.a.denominator]
        return [self.a.numerator, self.a.denominator, self.b.numerator, self.b.denominator]

    def to_float(self) -> float:
        return float(self.a) + float(self.b) * math.sqrt(self.d)

    def to_rational_bounds(self, k: int = 10**18) -> tuple[Fraction, Fraction]:
        if self.d == 1 or self.b == 0:
            return self.a, self.a
        r = math.isqrt(self.d * k * k)
        s_lo, s_hi = Fraction(r, k), Fraction(r + 1, k)
        return (self.a + self.b * s_lo, self.a + self.b * s_hi) if self.b > 0 else (self.a + self.b * s_hi, self.a + self.b * s_lo)


def _bits_to_idx(bits: int, n: int) -> int:
    idx = 0
    for q in range(n - 1, -1, -1):
        x = (bits >> (n + q)) & 1
        z = (bits >> q) & 1
        d = 1 if (x, z) == (1, 0) else 2 if (x, z) == (1, 1) else 3 if (x, z) == (0, 1) else 0
        idx = idx * 4 + d
    return idx


def _idx_to_bits(idx: int, n: int) -> int:
    x = 0
    z = 0
    v = idx
    for q in range(n):
        d = v & 3
        v >>= 2
        if d in (1, 2):
            x |= 1 << q
        if d in (2, 3):
            z |= 1 << q
    return (x << n) | z


def _bits_to_pauli_str(bits: int, n: int) -> str:
    chars = []
    for q in range(n - 1, -1, -1):
        x = (bits >> (n + q)) & 1
        z = (bits >> q) & 1
        chars.append("X" if (x, z) == (1, 0) else "Y" if (x, z) == (1, 1) else "Z" if (x, z) == (0, 1) else "I")
    return "".join(chars)


def _pure_pauli(amps: Sequence[tuple[int, int]], n: int, d_rad: int = 1) -> tuple[_QVal, ...]:
    hilb = 1 << n
    norm2 = Fraction(sum(r * r + im * im for r, im in amps))
    dim = 1 << (2 * n)
    mask_n = hilb - 1
    out: list[_QVal] = []
    for p_idx in range(dim):
        bits = _idx_to_bits(p_idx, n)
        x, z = bits >> n, bits & mask_n
        ny = (x & z).bit_count()
        acc_re = 0
        acc_im = 0
        for j in range(hilb):
            rj, ij = amps[j]
            if rj == 0 and ij == 0:
                continue
            rk, ik = amps[j ^ x]
            if rk == 0 and ik == 0:
                continue
            ph = (ny + 2 * (z & j).bit_count()) & 3
            if ph == 0:
                pr, pi = rj, ij
            elif ph == 1:
                pr, pi = -ij, rj
            elif ph == 2:
                pr, pi = -rj, -ij
            else:
                pr, pi = ij, -rj
            acc_re += rk * pr + ik * pi
            acc_im += rk * pi - ik * pr
        if acc_im != 0:
            raise MagicWorkerError(f"Hermitian check failed at p_idx={p_idx}")
        out.append(_QVal(Fraction(acc_re) / norm2, Fraction(0), d_rad))
    return tuple(out)


def _tensor_q(va: Sequence[_QVal], vb: Sequence[_QVal]) -> tuple[_QVal, ...]:
    da, db = va[0].d, vb[0].d
    d = db if da == 1 else da
    if da != d:
        va = tuple(_QVal(x.a, Fraction(0), d) for x in va)
    if db != d:
        vb = tuple(_QVal(x.a, Fraction(0), d) for x in vb)
    return tuple(a * b for a in va for b in vb)


def _diag_amps(n: int, fn: Any) -> list[tuple[int, int]]:
    ph = ((1, 0), (0, 1), (-1, 0), (0, -1))
    return [ph[int(fn(tuple((j >> q) & 1 for q in range(n)))) & 3] for j in range(1 << n)]


def _dicke(n: int, w: int) -> list[tuple[int, int]]:
    return [(1, 0) if j.bit_count() == w else (0, 0) for j in range(1 << n)]


def build_standalone_target(state_id: str) -> tuple[int, str, tuple[_QVal, ...]]:
    """Build `(n_qubits, field, target_pauli)` standalone without external imports."""
    if state_id not in _STANDALONE_STATE_META:
        raise MagicWorkerError(f"unknown state_id {state_id!r}")
    n, field, _ = _STANDALONE_STATE_META[state_id]
    h1 = (_QVal(Fraction(1), Fraction(0), 2), _QVal(Fraction(0), Fraction(1, 2), 2), _QVal(Fraction(0), Fraction(1, 2), 2), _QVal(Fraction(0), Fraction(0), 2))
    t1 = (_QVal(Fraction(1), Fraction(0), 3), _QVal(Fraction(0), Fraction(1, 3), 3), _QVal(Fraction(0), Fraction(1, 3), 3), _QVal(Fraction(0), Fraction(1, 3), 3))

    def _tpow(base: tuple[_QVal, ...], k: int) -> tuple[_QVal, ...]:
        cur = base
        for _ in range(k - 1):
            cur = _tensor_q(cur, base)
        return cur

    if state_id == "1q_h":
        vec = h1
    elif state_id == "1q_t":
        vec = t1
    elif state_id == "2q_cs":
        vec = _pure_pauli([(1, 0), (1, 0), (1, 0), (0, 1)], 2)
    elif state_id == "3q_ccz":
        vec = _pure_pauli([(1, 0)] * 7 + [(-1, 0)], 3)
    elif state_id == "3q_hoggar":
        vec = _pure_pauli([(1, 1), (0, 0), (-1, 0), (1, 0), (0, -1), (1, 0), (0, 0), (0, 0)], 3)
    elif state_id == "3q_w3":
        vec = _pure_pauli(_dicke(3, 1), 3)
    elif state_id == "3q_cs_tri":
        vec = _pure_pauli(_diag_amps(3, lambda b: b[0] * b[1] + b[1] * b[2] + b[0] * b[2]), 3)
    elif state_id == "3q_h_tensor3":
        vec = _tpow(h1, 3)
    elif state_id == "3q_t_tensor3":
        vec = _tpow(t1, 3)
    elif state_id == "4q_h_tensor4":
        vec = _tpow(h1, 4)
    elif state_id == "4q_t_tensor4":
        vec = _tpow(t1, 4)
    elif state_id == "4q_choi_u2":
        u5 = (((-1, -2), (3, 1), (1, -3), (0, 0)), ((1, -3), (-3, -1), (-1, -2), (0, 0)), ((3, 1), (1, 2), (-3, -1), (0, 0)), ((0, 0), (0, 0), (0, 0), (5, 0)))
        amps = [(0, 0)] * 16
        for j in range(4):
            for r in range(4):
                amps[(j << 2) | r] = u5[r][j]
        vec = _pure_pauli(amps, 4)
    elif state_id == "4q_cccz":
        vec = _pure_pauli([(1, 0)] * 15 + [(-1, 0)], 4)
    elif state_id == "4q_cs_tensor2":
        cs = _pure_pauli([(1, 0), (1, 0), (1, 0), (0, 1)], 2)
        vec = _tensor_q(cs, cs)
    elif state_id == "4q_w4":
        vec = _pure_pauli(_dicke(4, 1), 4)
    elif state_id == "4q_dicke_4_2":
        vec = _pure_pauli(_dicke(4, 2), 4)
    elif state_id == "4q_cs_ring4":
        vec = _pure_pauli(_diag_amps(4, lambda b: b[0] * b[1] + b[1] * b[2] + b[2] * b[3] + b[3] * b[0]), 4)
    elif state_id == "4q_ccz123_cs34":
        vec = _pure_pauli(_diag_amps(4, lambda b: 2 * (b[0] * b[1] * b[2]) + (b[2] * b[3])), 4)
    elif state_id == "4q_h_otimes_ccz":
        vec = _tensor_q(h1, _pure_pauli([(1, 0)] * 7 + [(-1, 0)], 3))
    elif state_id == "5q_h_tensor5":
        vec = _tpow(h1, 5)
    elif state_id == "5q_t_tensor5":
        vec = _tpow(t1, 5)
    elif state_id == "5q_ccccz":
        vec = _pure_pauli([(1, 0)] * 31 + [(-1, 0)], 5)
    elif state_id == "5q_cs_otimes_ccz":
        vec = _tensor_q(_pure_pauli([(1, 0), (1, 0), (1, 0), (0, 1)], 2), _pure_pauli([(1, 0)] * 7 + [(-1, 0)], 3))
    elif state_id == "5q_w5":
        vec = _pure_pauli(_dicke(5, 1), 5)
    elif state_id == "5q_dicke_5_2":
        vec = _pure_pauli(_dicke(5, 2), 5)
    elif state_id == "5q_ccz123_ccz345":
        vec = _pure_pauli(_diag_amps(5, lambda b: 2 * ((b[0] * b[1] * b[2]) ^ (b[2] * b[3] * b[4]))), 5)
    elif state_id == "5q_cs_ring5":
        vec = _pure_pauli(_diag_amps(5, lambda b: b[0] * b[1] + b[1] * b[2] + b[2] * b[3] + b[3] * b[4] + b[4] * b[0]), 5)
    elif state_id == "5q_cccz1234_cs45":
        vec = _pure_pauli(_diag_amps(5, lambda b: 2 * (b[0] * b[1] * b[2] * b[3]) + (b[3] * b[4])), 5)
    else:
        raise MagicWorkerError(f"unhandled state_id {state_id!r}")
    return n, field, vec


def _iter_lagrangian_tables(n: int) -> Iterator[tuple[list[int], list[int], list[int]]]:
    """Yield `(gens_bits, pauli_indices, canonical_signs)` for every canonical Lagrangian subspace of F_2^{2n}."""
    size = 1 << n
    mask_n = size - 1
    bits_to_idx = [_bits_to_idx(b, n) for b in range(1 << (2 * n))]
    lsb_idx = [(m & -m).bit_length() - 1 if m else 0 for m in range(size)]
    for k in range(n + 1):
        num_sym_bits = k * (k + 1) // 2
        pair_pos = [(a, b) for a in range(k) for b in range(a, k)]
        if k == 0:
            rref_iter = [((), tuple(range(n)), ())]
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


def _exact_int_wht_max(
    y_num: Sequence[int],
    p_indices_table: Sequence[Sequence[int]],
    c_signs_table: Sequence[Sequence[int]],
    n: int,
) -> tuple[int, int, int]:
    """Exact arbitrary-precision Python int exhaustive scan over all |stab(n)| states."""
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
                for off in range(step):
                    a = u[base + off]
                    b = u[base + off + step]
                    u[base + off] = a + b
                    u[base + off + step] = a - b
            step = stride
        for mask, val in enumerate(u):
            av = val if val >= 0 else -val
            if av > max_abs:
                max_abs = av
                best_sub = sub_idx
                best_mask = mask
    return max_abs, best_sub, best_mask


def _state_sparse_col(
    p_idx: Sequence[int],
    c_sgn: Sequence[int],
    sign_mask: int,
) -> list[tuple[int, int]]:
    return [
        (p_idx[m], -c_sgn[m] if ((m & sign_mask).bit_count() & 1) else c_sgn[m])
        for m in range(len(p_idx))
    ]


def _state_signed_gens(gens_bits: Sequence[int], sign_mask: int, n: int) -> list[str]:
    return [
        ("-" if ((sign_mask >> i) & 1) else "+") + _bits_to_pauli_str(gens_bits[i], n)
        for i in range(n)
    ]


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
# GPU FP64 Column-Generation + Exact CRT Polishing Pipeline (Lazy Torch/SciPy)
# ---------------------------------------------------------------------------
def _build_gpu_tables(n: int, device: Any) -> dict[str, Any]:
    import numpy as np
    import torch

    gens_list: list[list[int]] = []
    pidx_list: list[list[int]] = []
    csgn_list: list[list[int]] = []
    for g, p, s in _iter_lagrangian_tables(n):
        gens_list.append(g)
        pidx_list.append(p)
        csgn_list.append(s)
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
    }


def _gpu_wht_price_fp64(y_np: Any, tbl: dict[str, Any], device: Any) -> Any:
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


def _gpu_wht_max_abs_exact_i64(y_num: Sequence[int], tbl: dict[str, Any], device: Any) -> tuple[int, int, int] | None:
    """Fast exact int64 WHT pre-check on GPU when max possible partial sum < 2^62; else None (fall back to Python int)."""
    import torch

    n = tbl["n"]
    max_sum = sum(abs(v) for v in y_num)
    if max_sum >= (1 << 61):
        return None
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
    abs_u = u.abs()
    flat_idx = int(torch.argmax(abs_u).item())
    sub_idx = flat_idx // size
    sign_mask = flat_idx % size
    max_val = int(abs_u[sub_idx, sign_mask].item())
    return max_val, sub_idx, sign_mask


def _solve_primal_exact(
    support_keys: Sequence[tuple[int, int]],
    target: Sequence[_QVal],
    tbl: dict[str, Any],
) -> tuple[list[tuple[int, int]], list[_QVal]] | None:
    """Polish FP64 support columns into exact `Q` or `Q(sqrt(d))` primal weights via CRT + exact check."""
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
    r = len(keys_ind)

    mat_rows = [[0] * r for _ in range(dim)]
    for j, col in enumerate(cols_ind):
        for row_i, sgn in col:
            mat_rows[row_i][j] = sgn

    a_nums, a_den = _scale_fractions_to_ints([t.a for t in target])
    x_a = exact_rational_solve_crt(mat_rows, a_nums, a_den)
    if x_a is None:
        return None

    if d_rad == 1:
        weights = [_QVal(xa, Fraction(0), 1) for xa in x_a]
    else:
        b_nums, b_den = _scale_fractions_to_ints([t.b for t in target])
        if all(v == 0 for v in b_nums):
            x_b = [Fraction(0)] * r
        else:
            x_b = exact_rational_solve_crt(mat_rows, b_nums, b_den)
            if x_b is None:
                return None
        weights = [_QVal(xa, xb, d_rad) for xa, xb in zip(x_a, x_b)]

    # Drop exact zeros and double-check exact reconstruction
    nonzero_keys: list[tuple[int, int]] = []
    nonzero_w: list[_QVal] = []
    recon = [_QVal(Fraction(0), Fraction(0), d_rad)] * dim
    for key, col, w in zip(keys_ind, cols_ind, weights):
        if w.sign() == 0:
            continue
        nonzero_keys.append(key)
        nonzero_w.append(w)
        for row_i, sgn in col:
            recon[row_i] = recon[row_i] + (w if sgn == 1 else -w)
    if any(recon[k] != target[k] for k in range(dim)):
        return None
    return nonzero_keys, nonzero_w


def _polish_dual_exact(
    y_fp64: Any,
    primal_keys: Sequence[tuple[int, int]],
    primal_weights: Sequence[_QVal],
    tbl: dict[str, Any],
    device: Any,
) -> tuple[list[int], int, bool]:
    """Polish FP64 dual vector into an EXHAUSTIVELY VERIFIED exact rational dual `(y_num, y_den, zero_gap_hit)`.

    Tries:
      1. Centered optimal-face rational projection (`A_S^T y = sign(x_S)`) via Chebyshev-center LP
         on near-tight non-support states + small-denominator rounding on free coordinates + CRT solve;
      2. Active-facet extreme-vertex exact CRT solve (`M y = s`);
      3. Fail-safe exact rational scaling `Y / max(D_y, max_abs_dot)` guaranteeing exact dual feasibility!
    """
    import numpy as np
    from scipy.optimize import linprog
    import scipy.sparse as sp
    import torch

    n = tbl["n"]
    dim = 1 << (2 * n)
    size = 1 << n
    pidx_cpu = tbl["pidx_cpu"]
    csgn_cpu = tbl["csgn_cpu"]
    primal_set = set(primal_keys)
    primal_signs = [w.sign() for w in primal_weights]

    def _check_exact_max(y_n: Sequence[int]) -> tuple[int, int, int]:
        fast = _gpu_wht_max_abs_exact_i64(y_n, tbl, device)
        if fast is not None:
            return fast
        return _exact_int_wht_max(y_n, pidx_cpu, csgn_cpu, n)

    # Collect initial near-tight non-support states via GPU FP64 WHT
    u_fp = _gpu_wht_price_fp64(y_fp64, tbl, device)
    abs_u = u_fp.abs().reshape(-1)
    k_near = min(2048, abs_u.numel())
    top_vals, top_flat = torch.topk(abs_u, k=k_near)
    near_keys: list[tuple[int, int]] = []
    near_set: set[tuple[int, int]] = set(primal_set)
    for fi in top_flat.cpu().tolist():
        key = (fi // size, fi % size)
        if key not in near_set:
            near_set.add(key)
            near_keys.append(key)

    # Build sparse A_S^T rows (|S| x dim)
    r_s = len(primal_keys)
    s_rows_dense = [[0] * dim for _ in range(r_s)]
    for i, (sub_i, sm) in enumerate(primal_keys):
        for p_i, sg in _state_sparse_col(pidx_cpu[sub_i], csgn_cpu[sub_i], sm):
            s_rows_dense[i][p_i] = sg

    # Determine pivot columns of A_S^T (dependent coordinates of y) vs free coordinates
    s_cols_sparse: list[list[tuple[int, int]]] = [[] for _ in range(dim)]
    for i in range(r_s):
        for j in range(dim):
            if s_rows_dense[i][j] != 0:
                s_cols_sparse[j].append((i, s_rows_dense[i][j]))
    piv_cols = select_independent_columns_mod_p(s_cols_sparse, r_s)
    piv_set = set(piv_cols)
    free_cols = [j for j in range(dim) if j not in piv_set]

    # Attempt 1: Chebyshev-centered optimal-face rational rounding (up to 8 cutting-plane rounds)
    y_center = np.asarray(y_fp64, dtype=np.float64).copy()
    if len(piv_cols) == r_s and r_s < dim:
        for _round in range(8):
            # Solve max tau s.t. A_S^T y = sigma_S, A_near^T y + tau <= 1, -A_near^T y + tau <= 1
            n_near = min(len(near_keys), 2500)
            eq_rows, eq_cols, eq_data = [], [], []
            for i, (sub_i, sm) in enumerate(primal_keys):
                for p_i, sg in _state_sparse_col(pidx_cpu[sub_i], csgn_cpu[sub_i], sm):
                    eq_rows.append(i)
                    eq_cols.append(p_i)
                    eq_data.append(float(sg))
            a_eq = sp.csc_matrix((eq_data, (eq_rows, eq_cols)), shape=(r_s, dim + 1))
            b_eq = np.asarray(primal_signs, dtype=np.float64)

            ub_rows, ub_cols, ub_data = [], [], []
            for idx_n in range(n_near):
                sub_i, sm = near_keys[idx_n]
                col_entries = _state_sparse_col(pidx_cpu[sub_i], csgn_cpu[sub_i], sm)
                r_pos = 2 * idx_n
                r_neg = 2 * idx_n + 1
                for p_i, sg in col_entries:
                    ub_rows.append(r_pos)
                    ub_cols.append(p_i)
                    ub_data.append(float(sg))
                    ub_rows.append(r_neg)
                    ub_cols.append(p_i)
                    ub_data.append(float(-sg))
                ub_rows.extend((r_pos, r_neg))
                ub_cols.extend((dim, dim))
                ub_data.extend((1.0, 1.0))
            a_ub = sp.csc_matrix((ub_data, (ub_rows, ub_cols)), shape=(2 * n_near, dim + 1))
            b_ub = np.ones(2 * n_near, dtype=np.float64)
            c_obj = np.zeros(dim + 1, dtype=np.float64)
            c_obj[dim] = -1.0
            bounds = [(-2.0, 2.0)] * dim + [(0.0, 1.0)]
            cheb = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
            if cheb.success and cheb.x is not None:
                y_center = cheb.x[:dim]

            sub_piv_mat = [[s_rows_dense[i][j] for j in piv_cols] for i in range(r_s)]
            hit_viol_key: tuple[int, int] | None = None
            for den_cap in (32, 256, 4096, 100_000):
                y_free_fracs = [Fraction(float(y_center[j])).limit_denominator(den_cap) for j in free_cols]
                rhs_fracs = [Fraction(primal_signs[i]) for i in range(r_s)]
                for f_idx, col_j in enumerate(free_cols):
                    yf = y_free_fracs[f_idx]
                    if yf == 0:
                        continue
                    for i in range(r_s):
                        v = s_rows_dense[i][col_j]
                        if v != 0:
                            rhs_fracs[i] -= yf * v
                rhs_nums, rhs_den = _scale_fractions_to_ints(rhs_fracs)
                y_piv_fracs = exact_rational_solve_crt(sub_piv_mat, rhs_nums, rhs_den)
                if y_piv_fracs is None:
                    continue
                y_full = [Fraction(0)] * dim
                for f_idx, col_j in enumerate(free_cols):
                    y_full[col_j] = y_free_fracs[f_idx]
                for p_idx_i, col_j in enumerate(piv_cols):
                    y_full[col_j] = y_piv_fracs[p_idx_i]
                y_n, y_d = _scale_fractions_to_ints(y_full)
                m_abs, v_sub, v_mask = _check_exact_max(y_n)
                if m_abs <= y_d:
                    # Verify exact integer WHT on Python int to eliminate any int64 assumption
                    py_abs, _, _ = _exact_int_wht_max(y_n, pidx_cpu, csgn_cpu, n)
                    if py_abs <= y_d:
                        return y_n, y_d, True
                else:
                    hit_viol_key = (v_sub, v_mask)
            if hit_viol_key is not None and hit_viol_key not in near_set:
                near_set.add(hit_viol_key)
                near_keys.insert(0, hit_viol_key)
            else:
                break

    # Attempt 2: Square extreme-vertex exact solve M y = s (especially when r_s == dim or face is tight)
    cand_rows = [list(r) for r in s_rows_dense]
    cand_signs = list(primal_signs)
    u_center = _gpu_wht_price_fp64(y_center, tbl, device).cpu().numpy()
    for sub_i, sm in near_keys[:1500]:
        val = float(u_center[sub_i, sm])
        if abs(abs(val) - 1.0) <= 1e-6:
            row = [0] * dim
            for p_i, sg in _state_sparse_col(pidx_cpu[sub_i], csgn_cpu[sub_i], sm):
                row[p_i] = sg
            cand_rows.append(row)
            cand_signs.append(1 if val >= 0.0 else -1)
    if len(cand_rows) >= dim:
        sel = _select_independent_rows_mod_p(cand_rows, dim, _CRT_PRIMES[0])
        if len(sel) == dim:
            m_sq = [cand_rows[i] for i in sel]
            s_sq = [cand_signs[i] for i in sel]
            y_ext = exact_rational_solve_crt(m_sq, s_sq, 1)
            if y_ext is not None:
                y_n, y_d = _scale_fractions_to_ints(y_ext)
                py_abs, _, _ = _exact_int_wht_max(y_n, pidx_cpu, csgn_cpu, n)
                if py_abs <= y_d:
                    return y_n, y_d, True

    # Attempt 3: Guaranteed fail-safe exact rational scaling over ALL |stab(n)| states!
    y_rat = [Fraction(float(v)).limit_denominator(10_000_000) for v in y_center]
    y_n, y_d = _scale_fractions_to_ints(y_rat)
    py_abs, _, _ = _exact_int_wht_max(y_n, pidx_cpu, csgn_cpu, n)
    y_d_feas = max(y_d, py_abs)
    g = y_d_feas
    for v in y_n:
        if v != 0:
            g = math.gcd(g, abs(v))
    return [v // g for v in y_n], y_d_feas // g, False


def solve_single_state_gpu_fp64(
    state_id: str,
    tbl: dict[str, Any],
    device: Any,
    *,
    max_cg_iters: int = 120,
    tol_viol: float = 1e-11,
) -> dict[str, Any]:
    """Run FP64 GPU column generation + exact CRT rational/Q(sqrt(d)) polishing for one state."""
    import numpy as np
    from scipy.optimize import linprog
    import scipy.sparse as sp
    import torch

    t0 = time.perf_counter()
    n, field, target = build_standalone_target(state_id)
    if tbl["n"] != n:
        raise MagicWorkerError(f"table n={tbl['n']} != state n={n}")
    dim = 1 << (2 * n)
    size = 1 << n
    pidx_cpu = tbl["pidx_cpu"]
    csgn_cpu = tbl["csgn_cpu"]
    gens_cpu = tbl["gens"]

    b_np = np.asarray([t.to_float() for t in target], dtype=np.float64)
    if not np.all(np.isfinite(b_np)):
        raise MagicWorkerError(f"{state_id}: non-finite target vector")

    # Seed working set: computational basis (subspace 0) + st-norm aligned top columns
    active_keys: list[tuple[int, int]] = []
    active_set: set[tuple[int, int]] = set()
    for sm in range(size):
        key = (0, sm)
        active_set.add(key)
        active_keys.append(key)

    y_init = np.sign(b_np) / float(size)
    u0 = _gpu_wht_price_fp64(y_init, tbl, device).abs().reshape(-1)
    k_seed = min(max(256, 4 * dim), u0.numel())
    _, top0 = torch.topk(u0, k=k_seed)
    for fi in top0.cpu().tolist():
        key = (fi // size, fi % size)
        if key not in active_set:
            active_set.add(key)
            active_keys.append(key)

    m_big = 1000.0
    max_viol = float("inf")
    y_fp64 = np.zeros(dim, dtype=np.float64)
    x_signed = np.zeros(len(active_keys), dtype=np.float64)
    cg_iters = 0
    primal_obj = float("nan")

    for it in range(1, max_cg_iters + 1):
        cg_iters = it
        m_act = len(active_keys)
        rows = np.empty(m_act * size * 2 + 2 * dim, dtype=np.int32)
        cols = np.empty(m_act * size * 2 + 2 * dim, dtype=np.int32)
        data = np.empty(m_act * size * 2 + 2 * dim, dtype=np.float64)
        pos = 0
        for j, (sub_i, sm) in enumerate(active_keys):
            col_entries = _state_sparse_col(pidx_cpu[sub_i], csgn_cpu[sub_i], sm)
            c_pos = 2 * j
            c_neg = 2 * j + 1
            for r_i, sgn in col_entries:
                rows[pos] = r_i
                cols[pos] = c_pos
                data[pos] = float(sgn)
                pos += 1
                rows[pos] = r_i
                cols[pos] = c_neg
                data[pos] = float(-sgn)
                pos += 1
        # Artificial slacks +/- I_dim
        s_base = 2 * m_act
        for k in range(dim):
            rows[pos] = k
            cols[pos] = s_base + 2 * k
            data[pos] = 1.0
            pos += 1
            rows[pos] = k
            cols[pos] = s_base + 2 * k + 1
            data[pos] = -1.0
            pos += 1

        n_vars = 2 * m_act + 2 * dim
        a_eq = sp.csc_matrix((data[:pos], (rows[:pos], cols[:pos])), shape=(dim, n_vars))
        c_vec = np.ones(n_vars, dtype=np.float64)
        c_vec[s_base:] = m_big
        res = linprog(c_vec, A_eq=a_eq, b_eq=b_np, bounds=(0.0, None), method="highs-ds")
        if not res.success or res.x is None:
            res = linprog(c_vec, A_eq=a_eq, b_eq=b_np, bounds=(0.0, None), method="highs")
        if not res.success or res.x is None:
            raise MagicWorkerError(f"{state_id}: HiGHS failed at CG iter {it}: {res.message}")

        z = res.x
        x_signed = z[0:s_base:2] - z[1:s_base:2]
        max_slack = float(np.max(z[s_base:])) if dim > 0 else 0.0
        primal_obj = float(res.fun)
        y_raw = np.asarray(res.eqlin.marginals, dtype=np.float64)
        if float(np.dot(b_np, y_raw)) < 0.0:
            y_fp64 = -y_raw
        else:
            y_fp64 = y_raw

        # GPU FP64 batched WHT pricing over ALL |stab(n)| states
        u_all = _gpu_wht_price_fp64(y_fp64, tbl, device).abs().reshape(-1)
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

        # Periodic safe pruning of deeply inactive columns at n=5
        if n >= 5 and len(active_keys) > 16000:
            keep: list[tuple[int, int]] = []
            for j, key in enumerate(active_keys):
                if j < len(x_signed) and abs(float(x_signed[j])) > 1e-11:
                    keep.append(key)
                else:
                    sub_i, sm = key
                    dot_v = sum(
                        y_fp64[p_i] * sg
                        for p_i, sg in _state_sparse_col(pidx_cpu[sub_i], csgn_cpu[sub_i], sm)
                    )
                    if abs(dot_v) >= 0.995:
                        keep.append(key)
            active_keys = keep
            active_set = set(keep)

    # Extract primal support ordered by |x_j| descending
    supp_pairs = [
        (abs(float(x_signed[j])), active_keys[j])
        for j in range(min(len(active_keys), len(x_signed)))
        if abs(float(x_signed[j])) > 1e-9
    ]
    supp_pairs.sort(key=lambda item: item[0], reverse=True)
    supp_keys = [k for _, k in supp_pairs]

    primal_res = _solve_primal_exact(supp_keys, target, tbl)
    if primal_res is None:
        raise MagicWorkerError(f"{state_id}: exact primal CRT polishing failed (|S|={len(supp_keys)})")
    p_keys, p_weights = primal_res

    y_num, y_den, zero_gap_hit = _polish_dual_exact(y_fp64, p_keys, p_weights, tbl, device)

    # Self-contained exact arithmetic summary check (zero floats!)
    d_rad = target[0].d
    zero_q = _QVal(Fraction(0), Fraction(0), d_rad)
    upper_q = zero_q
    for w in p_weights:
        upper_q = upper_q + w.abs()
    dual_dot_q = zero_q
    for k, yk in enumerate(y_num):
        if yk != 0:
            dual_dot_q = dual_dot_q + _QVal(target[k].a * yk, target[k].b * yk, d_rad)
    lower_q = _QVal(dual_dot_q.abs().a / y_den, dual_dot_q.abs().b / y_den, d_rad)
    gap_q = upper_q - lower_q
    if gap_q.sign() < 0:
        raise MagicWorkerError(f"{state_id}: impossible negative duality gap")

    _, _, lit_ref = _STANDALONE_STATE_META[state_id]
    support_json = [
        {
            "gens": _state_signed_gens(gens_cpu[sub_i], sm, n),
            "weight": w.to_json(),
        }
        for (sub_i, sm), w in zip(p_keys, p_weights)
    ]
    cert = {
        "schema": SCHEMA_MAGIC_EXACT_CERT,
        "kernel_authority": KERNEL_AUTHORITY,
        "cert_id": f"gpu7_{state_id}",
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
        "literature_ref": lit_ref,
        "solver_meta": {
            "cg_iters": cg_iters,
            "fp64_primal_obj": round(primal_obj, 12),
            "fp64_max_viol": round(max_viol, 12),
            "zero_gap_polish_hit": bool(zero_gap_hit),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        },
    }
    return cert


def _standalone_verify_cert_gate(cert: Mapping[str, Any]) -> tuple[bool, bool, str]:
    """Quick standalone check of gap <= 1e-6 and literature parity inside the remote worker."""
    state_id = str(cert["state_id"])
    n, field, target = build_standalone_target(state_id)
    d_rad = _STANDALONE_FIELD_RADICANDS[field]
    cb = cert["claimed_bounds"]
    def _from_j(raw: Sequence[int]) -> _QVal:
        if len(raw) == 2:
            return _QVal(Fraction(int(raw[0]), int(raw[1])), Fraction(0), d_rad)
        return _QVal(Fraction(int(raw[0]), int(raw[1])), Fraction(int(raw[2]), int(raw[3])), d_rad)
    lo = _from_j(cb["lower"])
    hi = _from_j(cb["upper"])
    gap = hi - lo
    gap_ok = (gap - _QVal(GPU7_PILOT_MAX_GAP, Fraction(0), d_rad)).sign() <= 0
    if not gap_ok:
        return False, False, f"gap_exceeds_1e-6:{gap.to_float():.3e}"
    lit_ref = cert.get("literature_ref")
    if isinstance(lit_ref, Mapping) and lit_ref.get("value") is not None:
        ref_f = Fraction(str(lit_ref["value"]))
        tol_f = Fraction(str(lit_ref.get("tol", float(GPU7_PILOT_REF_TOL))))
        lo_r, _ = lo.to_rational_bounds()
        _, hi_r = hi.to_rational_bounds()
        if lo_r > ref_f + tol_f or hi_r < ref_f - tol_f:
            return False, False, f"lit_mismatch:[{float(lo_r):.6f},{float(hi_r):.6f}]_vs_{lit_ref['value']}"
    return True, (gap.sign() == 0), "ok"


def run_remote_gpu7_session() -> int:
    """Entry point executed on Colab H100/A100 by `R6GpuQueue` (with checkpoint/resume)."""
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    dev_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float64)
    sku = verify_fp64_gpu_hardware_lock(
        device_name=dev_name,
        dtype_name=str(torch.get_default_dtype()),
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32),
        cuda_available=cuda_ok,
    )
    device = torch.device("cuda:0")

    cp_path = Path(os.environ.get("R6_CHECKPOINT_PATH", "/content/r6_checkpoint.json"))
    res_path = Path(os.environ.get("R6_RESULT_PATH", "/content/r6_result.json"))
    suite_name = os.environ.get("R6_MAGIC_SUITE", "pilot").strip().lower()
    if suite_name == "pilot":
        state_ids = list(PILOT_STATE_IDS)
    elif suite_name == "production":
        state_ids = list(PILOT_STATE_IDS) + list(PRODUCTION_EXTRA_STATE_IDS)
    elif suite_name == "production_extra":
        state_ids = list(PRODUCTION_EXTRA_STATE_IDS)
    else:
        state_ids = [s.strip() for s in suite_name.split(",") if s.strip()]

    completed: dict[str, dict[str, Any]] = {}
    if cp_path.is_file():
        try:
            prev = json.loads(cp_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("certificates_by_state"), dict):
                completed = dict(prev["certificates_by_state"])
        except Exception:
            completed = {}

    table_cache: dict[int, dict[str, Any]] = {}
    t_all = time.perf_counter()
    errors: dict[str, str] = {}

    for sid in state_ids:
        if sid in completed:
            print(f"[GPU-7 RESUME] skipping already-certified {sid}", flush=True)
            continue
        n_q, _, _ = _STANDALONE_STATE_META[sid]
        if n_q not in table_cache:
            t_b = time.perf_counter()
            table_cache[n_q] = _build_gpu_tables(n_q, device)
            print(
                f"[GPU-7 TABLE] built n={n_q} ({table_cache[n_q]['M']} subspaces) in {time.perf_counter()-t_b:.2f}s",
                flush=True,
            )
        try:
            cert = solve_single_state_gpu_fp64(sid, table_cache[n_q], device)
            ok, is_zg, note = _standalone_verify_cert_gate(cert)
            if not ok:
                errors[sid] = note
                print(f"[GPU-7 FAIL] {sid}: {note}", flush=True)
            else:
                completed[sid] = cert
                print(
                    f"[GPU-7 CERT] {sid} (n={n_q}) | strong_duality={is_zg} | "
                    f"cg={cert['solver_meta']['cg_iters']} | {cert['solver_meta']['elapsed_sec']:.2f}s",
                    flush=True,
                )
        except Exception as exc:
            errors[sid] = str(exc)[:240]
            print(f"[GPU-7 ERR] {sid}: {errors[sid]}", flush=True)

        cp_path.write_text(
            json.dumps(
                {
                    "schema": "physproof-gpu7-checkpoint/v1",
                    "suite": suite_name,
                    "completed_states": list(completed.keys()),
                    "errors": errors,
                    "certificates_by_state": completed,
                },
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )

    certs_list = [completed[sid] for sid in state_ids if sid in completed]
    passed_count = 0
    zero_gap_count = 0
    five_q_count = 0
    for c in certs_list:
        ok, is_zg, _ = _standalone_verify_cert_gate(c)
        if ok:
            passed_count += 1
            if is_zg:
                zero_gap_count += 1
            if int(c["n_qubits"]) == 5:
                five_q_count += 1

    payload = {
        "schema": SCHEMA_MAGIC_GPU7_PILOT_RESULT,
        "kernel_authority": KERNEL_AUTHORITY,
        "lane": GPU7_LANE,
        "suite": suite_name,
        "machine_type": sku,
        "precision": "fp64",
        "allow_tf32": False,
        "epistemic_label": "exact_rational_certificate_pending_local_recheck",
        "elapsed_sec": round(time.perf_counter() - t_all, 3),
        "requested_states": state_ids,
        "pilot_certified_states_passed": passed_count,
        "exact_zero_gap_count": zero_gap_count,
        "five_qubit_certified_count": five_q_count,
        "errors": errors,
        "certificates": certs_list,
    }
    res_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    compact_summary = {
        k: v for k, v in payload.items() if k != "certificates"
    }
    compact_summary["certificates_sha256"] = hashlib.sha256(
        json.dumps(certs_list, sort_keys=True).encode("utf-8")
    ).hexdigest()
    print("__R6_RESULT_JSON__:" + json.dumps(compact_summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_remote_gpu7_session())
