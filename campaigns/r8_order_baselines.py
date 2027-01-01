#!/usr/bin/env python3
"""Round 8 Job ORDER: Exact Poset Feature Baselines, Interpretable Models & Controls.

Implements strictly permutation-invariant finite strict-poset feature extraction,
simple interpretable models (L2 logistic/multinomial/ridge regression, depth-<=4
CART decision trees, <=16 boosted stumps, and sparse <=6-pattern rule selectors),
fail-closed permutation-invariance / split-leakage / shuffled-label / trivial-feature
controls, and bootstrap / Wilson CI evaluators for objectives O1-O5.

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` root
`dependencies = []`, `KERNEL_AUTHORITY == 0`, zero PII / zero local paths).
Fast vectorized paths lazy-import `numpy`, `scipy`, or `torch` strictly inside
compute functions, with bit-identical pure-stdlib fallbacks.

Every numerical output is strictly labelled "computed, not proved"
(`kernel_authority == 0`).
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import random
from typing import Any, Callable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Constants, Schemas & Hard Fail-Closed Caps
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
EPISTEMIC_LABEL: str = "computed_not_proved"
EPISTEMIC_BANNER: str = "computed, not proved"
SCHEMA_R8_ORDER_BASELINES: str = "physproof-r8-order-baselines/v1"

WILSON_Z95: float = 1.959963984540054
DEFAULT_PERM_INVARIANCE_TOL: float = 1e-10
MAX_DECISION_TREE_DEPTH: int = 4
MAX_BOOSTED_ESTIMATORS: int = 16
MAX_BOOSTED_TREE_DEPTH: int = 2
MAX_SPARSE_PATTERNS: int = 6

O1_ERROR_RATIO_THRESHOLD: float = 0.70
O2_DEFAULT_TARGET_ACC: float = 0.95
O3_MAE_RATIO_THRESHOLD: float = 0.70
O4_MIN_GAIN_RETENTION: float = 0.80


class OrderBaselineValidationError(ValueError):
    """Fail-closed validation error for poset, invariance, leakage, or control guards."""


# ---------------------------------------------------------------------------
# Lazy Optional Accelerator Loaders (Zero Top-Level Third-Party Imports)
# ---------------------------------------------------------------------------
def _try_import_numpy() -> Any | None:
    try:
        import numpy as np  # type: ignore[import-not-found]
        return np
    except Exception:
        return None


def _try_import_scipy_sparse() -> tuple[Any, Any, Any] | None:
    try:
        from scipy.sparse import csr_matrix  # type: ignore[import-not-found]
        from scipy.sparse.linalg import LinearOperator, eigsh  # type: ignore[import-not-found]
        return csr_matrix, LinearOperator, eigsh
    except Exception:
        return None


def _try_import_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]
        return torch
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Canonical 3-Element (5 Classes) & 4-Element (16 Classes) Poset Catalog
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PosetPatternSpec:
    pattern_id: str
    short_name: str
    n_elements: int
    n_edges: int
    n_hasse_edges: int
    automorphism_size: int
    canonical_upper_tri: tuple[int, ...]
    hasse_edges: tuple[tuple[int, int], ...]
    dual_id: str
    description: str


P3_SPECS: tuple[PosetPatternSpec, ...] = (
    PosetPatternSpec(
        pattern_id="P3_0",
        short_name="antichain_3",
        n_elements=3,
        n_edges=0,
        n_hasse_edges=0,
        automorphism_size=6,
        canonical_upper_tri=(0, 0, 0),
        hasse_edges=(),
        dual_id="P3_0",
        description="3-antichain A3 (1+1+1): three mutually incomparable events",
    ),
    PosetPatternSpec(
        pattern_id="P3_1",
        short_name="chain2_plus_1",
        n_elements=3,
        n_edges=1,
        n_hasse_edges=1,
        automorphism_size=1,
        canonical_upper_tri=(0, 0, 1),
        hasse_edges=((1, 2),),
        dual_id="P3_1",
        description="C2 + 1: one comparable pair plus one isolated event",
    ),
    PosetPatternSpec(
        pattern_id="P3_2",
        short_name="lambda_3",
        n_elements=3,
        n_edges=2,
        n_hasse_edges=2,
        automorphism_size=2,
        canonical_upper_tri=(0, 1, 1),
        hasse_edges=((0, 2), (1, 2)),
        dual_id="P3_3",
        description="Lambda (A2 (+) 1): two incomparable events below one top event",
    ),
    PosetPatternSpec(
        pattern_id="P3_3",
        short_name="vee_3",
        n_elements=3,
        n_edges=2,
        n_hasse_edges=2,
        automorphism_size=2,
        canonical_upper_tri=(1, 1, 0),
        hasse_edges=((0, 1), (0, 2)),
        dual_id="P3_2",
        description="Vee (1 (+) A2): one bottom event below two incomparable events",
    ),
    PosetPatternSpec(
        pattern_id="P3_4",
        short_name="chain_3",
        n_elements=3,
        n_edges=3,
        n_hasse_edges=2,
        automorphism_size=1,
        canonical_upper_tri=(1, 1, 1),
        hasse_edges=((0, 1), (1, 2)),
        dual_id="P3_4",
        description="3-chain C3: totally ordered triple 0 < 1 < 2",
    ),
)

P4_SPECS: tuple[PosetPatternSpec, ...] = (
    PosetPatternSpec(
        pattern_id="P4_00",
        short_name="antichain_4",
        n_elements=4,
        n_edges=0,
        n_hasse_edges=0,
        automorphism_size=24,
        canonical_upper_tri=(0, 0, 0, 0, 0, 0),
        hasse_edges=(),
        dual_id="P4_00",
        description="4-antichain A4 (1+1+1+1): four mutually incomparable events",
    ),
    PosetPatternSpec(
        pattern_id="P4_01",
        short_name="chain2_plus_2iso",
        n_elements=4,
        n_edges=1,
        n_hasse_edges=1,
        automorphism_size=2,
        canonical_upper_tri=(0, 0, 0, 0, 0, 1),
        hasse_edges=((2, 3),),
        dual_id="P4_01",
        description="C2 + 1 + 1: one comparable pair plus two isolated events",
    ),
    PosetPatternSpec(
        pattern_id="P4_02",
        short_name="lambda_plus_1",
        n_elements=4,
        n_edges=2,
        n_hasse_edges=2,
        automorphism_size=2,
        canonical_upper_tri=(0, 0, 0, 0, 1, 1),
        hasse_edges=((1, 3), (2, 3)),
        dual_id="P4_03",
        description="Lambda + 1: two below one plus one isolated event",
    ),
    PosetPatternSpec(
        pattern_id="P4_03",
        short_name="vee_plus_1",
        n_elements=4,
        n_edges=2,
        n_hasse_edges=2,
        automorphism_size=2,
        canonical_upper_tri=(0, 0, 0, 1, 1, 0),
        hasse_edges=((1, 2), (1, 3)),
        dual_id="P4_02",
        description="Vee + 1: one below two plus one isolated event",
    ),
    PosetPatternSpec(
        pattern_id="P4_04",
        short_name="two_chains_2",
        n_elements=4,
        n_edges=2,
        n_hasse_edges=2,
        automorphism_size=2,
        canonical_upper_tri=(0, 0, 1, 1, 0, 0),
        hasse_edges=((0, 3), (1, 2)),
        dual_id="P4_04",
        description="C2 + C2 (2+2): two disjoint comparable pairs",
    ),
    PosetPatternSpec(
        pattern_id="P4_05",
        short_name="chain3_plus_1",
        n_elements=4,
        n_edges=3,
        n_hasse_edges=2,
        automorphism_size=1,
        canonical_upper_tri=(0, 0, 0, 1, 1, 1),
        hasse_edges=((1, 2), (2, 3)),
        dual_id="P4_05",
        description="C3 + 1: 3-chain plus one isolated event",
    ),
    PosetPatternSpec(
        pattern_id="P4_06",
        short_name="claw_up_4",
        n_elements=4,
        n_edges=3,
        n_hasse_edges=3,
        automorphism_size=6,
        canonical_upper_tri=(0, 0, 1, 0, 1, 1),
        hasse_edges=((0, 3), (1, 3), (2, 3)),
        dual_id="P4_08",
        description="3-claw up (A3 (+) 1): three incomparable events below one top",
    ),
    PosetPatternSpec(
        pattern_id="P4_07",
        short_name="fence_N",
        n_elements=4,
        n_edges=3,
        n_hasse_edges=3,
        automorphism_size=1,
        canonical_upper_tri=(0, 0, 1, 1, 1, 0),
        hasse_edges=((0, 3), (1, 2), (1, 3)),
        dual_id="P4_07",
        description="N-poset (4-fence): alternating zigzag 0 < 3 > 1 < 2",
    ),
    PosetPatternSpec(
        pattern_id="P4_08",
        short_name="claw_down_4",
        n_elements=4,
        n_edges=3,
        n_hasse_edges=3,
        automorphism_size=6,
        canonical_upper_tri=(1, 1, 1, 0, 0, 0),
        hasse_edges=((0, 1), (0, 2), (0, 3)),
        dual_id="P4_06",
        description="3-claw down (1 (+) A3): one bottom below three incomparable events",
    ),
    PosetPatternSpec(
        pattern_id="P4_09",
        short_name="chain3_fork_top",
        n_elements=4,
        n_edges=4,
        n_hasse_edges=3,
        automorphism_size=1,
        canonical_upper_tri=(0, 0, 1, 1, 1, 1),
        hasse_edges=((0, 3), (1, 2), (2, 3)),
        dual_id="P4_10",
        description="(C2 + 1) (+) 1: 3-chain sharing top element with a pendant bottom",
    ),
    PosetPatternSpec(
        pattern_id="P4_10",
        short_name="chain3_fork_bottom",
        n_elements=4,
        n_edges=4,
        n_hasse_edges=3,
        automorphism_size=1,
        canonical_upper_tri=(1, 1, 1, 0, 0, 1),
        hasse_edges=((0, 1), (0, 2), (2, 3)),
        dual_id="P4_09",
        description="1 (+) (C2 + 1): 3-chain sharing bottom element with a pendant top",
    ),
    PosetPatternSpec(
        pattern_id="P4_11",
        short_name="bowtie_crown_2",
        n_elements=4,
        n_edges=4,
        n_hasse_edges=4,
        automorphism_size=4,
        canonical_upper_tri=(0, 1, 1, 1, 1, 0),
        hasse_edges=((0, 2), (0, 3), (1, 2), (1, 3)),
        dual_id="P4_11",
        description="2-crown / bowtie (A2 (+) A2 = K2,2): two below two",
    ),
    PosetPatternSpec(
        pattern_id="P4_12",
        short_name="y_up_4",
        n_elements=4,
        n_edges=5,
        n_hasse_edges=3,
        automorphism_size=2,
        canonical_upper_tri=(0, 1, 1, 1, 1, 1),
        hasse_edges=((0, 2), (1, 2), (2, 3)),
        dual_id="P4_13",
        description="Y-up (A2 (+) C2): lambda feeding into a top edge 0,1 < 2 < 3",
    ),
    PosetPatternSpec(
        pattern_id="P4_13",
        short_name="y_down_4",
        n_elements=4,
        n_edges=5,
        n_hasse_edges=3,
        automorphism_size=2,
        canonical_upper_tri=(1, 1, 1, 1, 1, 0),
        hasse_edges=((0, 1), (1, 2), (1, 3)),
        dual_id="P4_12",
        description="Y-down (C2 (+) A2): bottom edge feeding into a vee 0 < 1 < 2,3",
    ),
    PosetPatternSpec(
        pattern_id="P4_14",
        short_name="diamond_4",
        n_elements=4,
        n_edges=5,
        n_hasse_edges=4,
        automorphism_size=2,
        canonical_upper_tri=(1, 1, 1, 0, 1, 1),
        hasse_edges=((0, 1), (0, 2), (1, 3), (2, 3)),
        dual_id="P4_14",
        description="Diamond B2 (1 (+) A2 (+) 1): 0 < 1,2 < 3",
    ),
    PosetPatternSpec(
        pattern_id="P4_15",
        short_name="chain_4",
        n_elements=4,
        n_edges=6,
        n_hasse_edges=3,
        automorphism_size=1,
        canonical_upper_tri=(1, 1, 1, 1, 1, 1),
        hasse_edges=((0, 1), (1, 2), (2, 3)),
        dual_id="P4_15",
        description="4-chain C4: totally ordered quadruple 0 < 1 < 2 < 3",
    ),
)

P3_IDS: tuple[str, ...] = tuple(spec.pattern_id for spec in P3_SPECS)
P4_IDS: tuple[str, ...] = tuple(spec.pattern_id for spec in P4_SPECS)
_P3_UT_TO_ID: dict[tuple[int, ...], str] = {s.canonical_upper_tri: s.pattern_id for s in P3_SPECS}
_P4_UT_TO_ID: dict[tuple[int, ...], str] = {s.canonical_upper_tri: s.pattern_id for s in P4_SPECS}

# Exact unit-upper-triangular 16x16 linear system M where T = M @ c_p4:
#   T[0]  = comb(N, 4)
#   T[1]  = M * comb(N - 2, 2)
#   T[2]  = #Lambda * (N - 3)
#   T[3]  = #Vee * (N - 3)
#   T[4]  = comb(M, 2) - sum comb(dout, 2) - sum comb(din, 2) - #C3
#   T[5]  = #C3 * (N - 3)
#   T[6]  = sum comb(din, 3)
#   T[7]  = (dout - 1)^T A (din - 1) - #C3
#   T[8]  = sum comb(dout, 3)
#   T[9]  = sum e_in[v] * (din[v] - 2), where e_in = A^T @ din
#   T[10] = sum e_out[v] * (dout[v] - 2), where e_out = A @ dout
#   T[11] = sum_{a < b} comb((A A^T)[a, b], 2)
#   T[12] = sum dout[v] * comb(din[v], 2)
#   T[13] = sum din[v] * comb(dout[v], 2)
#   T[14] = sum_{a, d} comb((A^2)[a, d], 2)
#   T[15] = din^T A dout
P4_OBS_MATRIX: tuple[tuple[int, ...], ...] = (
    (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    (0, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6),
    (0, 0, 1, 0, 0, 0, 3, 1, 0, 2, 0, 2, 2, 0, 1, 0),
    (0, 0, 0, 1, 0, 0, 0, 1, 3, 0, 2, 2, 0, 2, 1, 0),
    (0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 2, 2, 2, 2, 3),
    (0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 2, 2, 2, 4),
    (0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1),
    (0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 4, 4, 4, 2, 5),
    (0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 2, 3),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 2, 3),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
)

TRIVIAL_FEATURE_NAMES: tuple[str, ...] = (
    "n_elements",
    "pair_fraction",
    "links_per_event",
)

PATTERN_FEATURE_NAMES: tuple[str, ...] = (
    *(f"{pid.lower()}_frac" for pid in P3_IDS),
    *(f"{pid.lower()}_frac" for pid in P4_IDS),
)

INTERVAL_RATIO_FEATURE_NAMES: tuple[str, ...] = (
    "n0_ratio",
    "n1_ratio",
    "n2_ratio",
    "n3_ratio",
    "n4_ratio",
)

SPECTRAL_FEATURE_NAMES: tuple[str, ...] = (
    "comp_laplacian_lambda2",
    "comp_laplacian_lambda_max",
    "hasse_laplacian_lambda2",
    "hasse_laplacian_lambda_max",
)

FULL_FEATURE_NAMES: tuple[str, ...] = (
    "n_elements",
    "pair_fraction",
    "myrheim_meyer_dim",
    "links_per_event",
    "s_quarter",
    *PATTERN_FEATURE_NAMES,
    *INTERVAL_RATIO_FEATURE_NAMES,
    *SPECTRAL_FEATURE_NAMES,
)


def _solve_p4_back_substitution(observables: Sequence[int]) -> list[int]:
    """Exact arbitrary-precision integer back-substitution on unit-upper-triangular `P4_OBS_MATRIX`."""
    if len(observables) != 16:
        raise OrderBaselineValidationError(f"Expected 16 4-poset observables, got {len(observables)}")
    counts = [0] * 16
    for i in range(15, -1, -1):
        row = P4_OBS_MATRIX[i]
        acc = int(observables[i])
        for j in range(i + 1, 16):
            coeff = row[j]
            if coeff:
                acc -= coeff * counts[j]
        counts[i] = acc
    return counts


# ---------------------------------------------------------------------------
# Strict Poset Normalization, Validation & Canonical Small-Poset Classifiers
# ---------------------------------------------------------------------------
def _to_py_binary_matrix(adj: Any) -> list[list[int]]:
    """Convert any nested sequence / ndarray / tensor into a validated square 0/1 int matrix."""
    if hasattr(adj, "detach") and hasattr(adj, "cpu") and hasattr(adj, "tolist"):
        raw = adj.detach().cpu().tolist()
    elif hasattr(adj, "tolist"):
        raw = adj.tolist()
    else:
        raw = adj
    if not isinstance(raw, (list, tuple)):
        raise OrderBaselineValidationError("Adjacency matrix must be a 2D sequence or array")
    n = len(raw)
    out: list[list[int]] = []
    for r_idx, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise OrderBaselineValidationError(
                f"Adjacency matrix must be square ({n}x{n}); row {r_idx} has incompatible shape"
            )
        int_row: list[int] = []
        for c_idx, val in enumerate(row):
            if isinstance(val, bool):
                iv = 1 if val else 0
            elif isinstance(val, int):
                iv = val
            elif isinstance(val, float):
                if not math.isfinite(val) or val not in (0.0, 1.0):
                    raise OrderBaselineValidationError(
                        f"Non-binary entry {val!r} at ({r_idx}, {c_idx})"
                    )
                iv = int(val)
            else:
                raise OrderBaselineValidationError(
                    f"Unsupported matrix entry type {type(val).__name__} at ({r_idx}, {c_idx})"
                )
            if iv not in (0, 1):
                raise OrderBaselineValidationError(f"Non-binary entry {iv} at ({r_idx}, {c_idx})")
            int_row.append(iv)
        out.append(int_row)
    return out


def _to_numpy_binary_matrix(adj: Any, np: Any) -> Any:
    """Convert input to a validated 2D uint8 NumPy array with entries strictly in {0, 1}."""
    if hasattr(adj, "detach") and hasattr(adj, "cpu") and hasattr(adj, "numpy"):
        arr = adj.detach().cpu().numpy()
    else:
        arr = np.asarray(adj)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise OrderBaselineValidationError(
            f"Adjacency matrix must be 2D square, got shape {getattr(arr, 'shape', None)}"
        )
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8, copy=False)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise OrderBaselineValidationError("Adjacency matrix contains non-finite entries")
    if not np.all((arr == 0) | (arr == 1)):
        raise OrderBaselineValidationError("Adjacency matrix entries must be strictly binary (0 or 1)")
    return arr.astype(np.uint8, copy=False)


def validate_strict_poset(adj: Any, *, check_transitivity: bool = True) -> int:
    """Fail closed unless `adj` encodes a valid finite strict poset (irreflexive, asymmetric, transitive)."""
    np = _try_import_numpy()
    if np is not None:
        a = _to_numpy_binary_matrix(adj, np)
        n = int(a.shape[0])
        if n == 0:
            return 0
        if bool(np.any(np.diag(a) != 0)):
            raise OrderBaselineValidationError("Strict poset violation: self-loop on diagonal")
        if bool(np.any((a != 0) & (a.T != 0))):
            raise OrderBaselineValidationError("Strict poset violation: symmetric 2-cycle found")
        if check_transitivity:
            dt = np.float32 if n <= 8192 else np.float64
            af = a.astype(dt)
            p = af @ af
            if bool(np.any((p > 0.5) & (a == 0))):
                raise OrderBaselineValidationError(
                    "Strict poset violation: relation is not transitive (i < k < j without i < j)"
                )
        return n

    mat = _to_py_binary_matrix(adj)
    n = len(mat)
    future = [0] * n
    for i in range(n):
        if mat[i][i] != 0:
            raise OrderBaselineValidationError(f"Strict poset violation: self-loop at vertex {i}")
        mask = 0
        row = mat[i]
        for j in range(n):
            if row[j]:
                if mat[j][i]:
                    raise OrderBaselineValidationError(
                        f"Strict poset violation: symmetric 2-cycle ({i}, {j})"
                    )
                mask |= 1 << j
        future[i] = mask
    if check_transitivity:
        for i in range(n):
            fi = future[i]
            rem = fi
            while rem:
                lsb = rem & -rem
                k = lsb.bit_length() - 1
                if future[k] & ~fi:
                    raise OrderBaselineValidationError(
                        f"Strict poset violation: transitivity failed from vertex {i} via {k}"
                    )
                rem ^= lsb
    return n


def _canonical_upper_tri(adj_small: Sequence[Sequence[int]], k: int) -> tuple[int, ...]:
    """Return lexicographically smallest topological upper-triangular bitstring for a k-poset."""
    best: tuple[int, ...] | None = None
    for perm in itertools.permutations(range(k)):
        is_topo = True
        for i in range(k):
            pi = perm[i]
            for j in range(i):
                if adj_small[pi][perm[j]]:
                    is_topo = False
                    break
            if not is_topo:
                break
        if not is_topo:
            continue
        ut = tuple(
            int(adj_small[perm[i]][perm[j]])
            for i in range(k)
            for j in range(i + 1, k)
        )
        if best is None or ut < best:
            best = ut
    if best is None:
        raise OrderBaselineValidationError(f"Input {k}x{k} matrix has no topological order (cycle)")
    return best


def classify_3poset(adj3: Any) -> str:
    """Classify any 3x3 strict poset adjacency matrix into its canonical ID `P3_0..P3_4`."""
    mat = _to_py_binary_matrix(adj3)
    if len(mat) != 3:
        raise OrderBaselineValidationError(f"classify_3poset requires 3x3 matrix, got {len(mat)}x{len(mat)}")
    validate_strict_poset(mat, check_transitivity=True)
    ut = _canonical_upper_tri(mat, 3)
    return _P3_UT_TO_ID[ut]


def classify_4poset(adj4: Any) -> str:
    """Classify any 4x4 strict poset adjacency matrix into its canonical ID `P4_00..P4_15`."""
    mat = _to_py_binary_matrix(adj4)
    if len(mat) != 4:
        raise OrderBaselineValidationError(f"classify_4poset requires 4x4 matrix, got {len(mat)}x{len(mat)}")
    validate_strict_poset(mat, check_transitivity=True)
    ut = _canonical_upper_tri(mat, 4)
    return _P4_UT_TO_ID[ut]


def brute_force_p3_counts(adj: Any) -> dict[str, int]:
    """Exact O(N^3) brute-force induced 3-poset oracle for small N verification."""
    mat = _to_py_binary_matrix(adj)
    n = validate_strict_poset(mat, check_transitivity=True)
    counts = {pid: 0 for pid in P3_IDS}
    for i, j, k in itertools.combinations(range(n), 3):
        sub = (
            (0, mat[i][j], mat[i][k]),
            (mat[j][i], 0, mat[j][k]),
            (mat[k][i], mat[k][j], 0),
        )
        counts[_P3_UT_TO_ID[_canonical_upper_tri(sub, 3)]] += 1
    return counts


def brute_force_p4_counts(adj: Any) -> dict[str, int]:
    """Exact O(N^4) brute-force induced 4-poset oracle for small N verification."""
    mat = _to_py_binary_matrix(adj)
    n = validate_strict_poset(mat, check_transitivity=True)
    counts = {pid: 0 for pid in P4_IDS}
    for comb in itertools.combinations(range(n), 4):
        sub = tuple(tuple(mat[a][b] for b in comb) for a in comb)
        counts[_P4_UT_TO_ID[_canonical_upper_tri(sub, 4)]] += 1
    return counts


# ---------------------------------------------------------------------------
# Pure-Stdlib Analytical Invariants: Myrheim-Meyer & MAP-4b s_{1/4}
# ---------------------------------------------------------------------------
def f2_myrheim_meyer(dim: float) -> float:
    """Exact flat d-dimensional causal diamond pair fraction via `math.lgamma`."""
    if not math.isfinite(dim) or dim <= 0.0:
        raise ValueError(f"Dimension must be finite and positive, got {dim}")
    if dim == 1.0:
        return 1.0
    log_f2 = (
        math.lgamma(dim + 1.0)
        + math.lgamma(0.5 * dim)
        - math.log(2.0)
        - math.lgamma(1.5 * dim)
    )
    return math.exp(log_f2)


def invert_myrheim_meyer_dim(
    f2: float,
    *,
    min_dim: float = 1.0,
    max_dim: float = 20.0,
    iterations: int = 80,
) -> float:
    """Exact monotone inversion of Myrheim-Meyer `f2(d)` on `[min_dim, max_dim]` via `math.lgamma` bisection."""
    if not math.isfinite(f2) or f2 <= 0.0:
        return float(max_dim)
    if f2 >= f2_myrheim_meyer(min_dim):
        return float(min_dim)
    if f2 <= f2_myrheim_meyer(max_dim):
        return float(max_dim)
    lo, hi = float(min_dim), float(max_dim)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if f2_myrheim_meyer(mid) > f2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_cone_root_s14(out_degrees: Sequence[int], in_degrees: Sequence[int]) -> float:
    """Exact MAP-4b `s_{1/4}` cone-root statistic `(1/N) sum [(out/(N-1))^(1/4) + (in/(N-1))^(1/4)]`."""
    n = len(out_degrees)
    if n != len(in_degrees):
        raise OrderBaselineValidationError(
            f"Degree length mismatch: len(out)={n} vs len(in)={len(in_degrees)}"
        )
    if n <= 1:
        return 0.0
    inv_nm1 = 1.0 / float(n - 1)
    return math.fsum(
        ((int(od) * inv_nm1) ** 0.25) + ((int(idg) * inv_nm1) ** 0.25)
        for od, idg in zip(out_degrees, in_degrees)
    ) / float(n)


# ---------------------------------------------------------------------------
# Normalized Graph Laplacian Spectrum (Exact Dense / Deflated Sparse / Stdlib Jacobi)
# ---------------------------------------------------------------------------
def _jacobi_symmetric_eigenvalues_stdlib(mat: list[list[float]], *, max_sweeps: int = 80, tol: float = 1e-13) -> list[float]:
    """Pure-stdlib cyclic Jacobi eigensolver for a real symmetric matrix."""
    m = len(mat)
    if m == 0:
        return []
    if m == 1:
        return [float(mat[0][0])]
    a = [row[:] for row in mat]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(m - 1):
            ap = a[p]
            for q in range(p + 1, m):
                v = abs(ap[q])
                if v > max_off:
                    max_off = v
        if max_off <= tol:
            break
        for p in range(m - 1):
            for q in range(p + 1, m):
                apq = a[p][q]
                if abs(apq) <= tol * 0.1:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(m):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        a[r][p] = nrp
                        a[p][r] = nrp
                        a[r][q] = nrq
                        a[q][r] = nrq
    return sorted(float(a[i][i]) for i in range(m))


def _laplacian_extremes_stdlib(adj_undirected: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Pure-stdlib exact component-decomposed normalized Laplacian spectrum extremes."""
    n = len(adj_undirected)
    if n == 0:
        return {
            "lambda_min_nonzero": 0.0,
            "lambda_max": 0.0,
            "fiedler_lambda2": 0.0,
            "num_components": 0,
        }
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        row = adj_undirected[i]
        for j in range(i + 1, n):
            if row[j]:
                neighbors[i].append(j)
                neighbors[j].append(i)
    visited = [False] * n
    n_comp = 0
    l_min_nz = float("inf")
    l_max = 0.0
    for s in range(n):
        if visited[s]:
            continue
        n_comp += 1
        comp = [s]
        visited[s] = True
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for nb in neighbors[u]:
                if not visited[nb]:
                    visited[nb] = True
                    comp.append(nb)
        m = len(comp)
        if m <= 1:
            continue
        idx_map = {v: k for k, v in enumerate(comp)}
        inv_sqrt_d = [1.0 / math.sqrt(len(neighbors[v])) for v in comp]
        lap = [[0.0] * m for _ in range(m)]
        for ci, v in enumerate(comp):
            lap[ci][ci] = 1.0
            is_ci = inv_sqrt_d[ci]
            for nb in neighbors[v]:
                cj = idx_map[nb]
                lap[ci][cj] = -is_ci * inv_sqrt_d[cj]
        eigs = _jacobi_symmetric_eigenvalues_stdlib(lap)
        nz = [ev for ev in eigs if ev > 1e-9]
        if nz:
            l_min_nz = min(l_min_nz, nz[0])
        l_max = max(l_max, eigs[-1])
    if not math.isfinite(l_min_nz):
        l_min_nz = 0.0
    fiedler = l_min_nz if n_comp == 1 else 0.0
    return {
        "lambda_min_nonzero": float(l_min_nz),
        "lambda_max": float(l_max),
        "fiedler_lambda2": float(fiedler),
        "num_components": int(n_comp),
    }


def compute_normalized_laplacian_spectrum_extremes(
    adj_undirected: Any,
    *,
    use_numpy: bool = True,
    dense_threshold: int = 512,
) -> dict[str, Any]:
    """Compute exact lowest nonzero (Fiedler `lambda_2` when connected) and max eigenvalues of `L_sym`.

    Uses connected-component decomposition so disconnected graphs / isolated vertices never
    obscure the lowest strictly positive eigenvalue, and deflates each component's exact null
    vector `u = sqrt(d) / ||sqrt(d)||` for large sparse `eigsh` components (`m > dense_threshold`).
    """
    np = _try_import_numpy() if use_numpy else None
    if np is None:
        return _laplacian_extremes_stdlib(_to_py_binary_matrix(adj_undirected))

    w = np.asarray(adj_undirected, dtype=np.uint8)
    n = int(w.shape[0])
    if n == 0:
        return {
            "lambda_min_nonzero": 0.0,
            "lambda_max": 0.0,
            "fiedler_lambda2": 0.0,
            "num_components": 0,
        }
    deg = w.sum(axis=1, dtype=np.int64)
    if int(deg.sum()) == 0:
        return {
            "lambda_min_nonzero": 0.0,
            "lambda_max": 0.0,
            "fiedler_lambda2": 0.0,
            "num_components": int(n),
        }

    # Build adjacency lists via nonzero indices for O(N + |E|) connected components
    rows, cols = np.nonzero(w)
    counts = np.bincount(rows, minlength=n)
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = cols.astype(np.int64, copy=False)

    visited = [False] * n
    n_comp = 0
    l_min_nz = float("inf")
    l_max = 0.0
    sp = _try_import_scipy_sparse()

    for s in range(n):
        if visited[s]:
            continue
        n_comp += 1
        if int(counts[s]) == 0:
            visited[s] = True
            continue
        comp = [s]
        visited[s] = True
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            start = int(indptr[u])
            end = int(indptr[u + 1])
            for k_idx in range(start, end):
                nb = int(indices[k_idx])
                if not visited[nb]:
                    visited[nb] = True
                    comp.append(nb)
        m = len(comp)
        if m <= 1:
            continue

        idx = np.asarray(comp, dtype=np.int64)
        wc = w[np.ix_(idx, idx)]
        dc = wc.sum(axis=1, dtype=np.float64)
        inv_s = 1.0 / np.sqrt(dc)

        if m <= dense_threshold or sp is None:
            lap = np.eye(m, dtype=np.float64) - (inv_s[:, None] * wc.astype(np.float64) * inv_s[None, :])
            eigs = np.linalg.eigvalsh(lap)
            nz = eigs[eigs > 1e-9]
            if nz.size > 0:
                l_min_nz = min(l_min_nz, float(nz[0]))
            l_max = max(l_max, float(eigs[-1]))
        else:
            csr_matrix, LinearOperator, eigsh = sp
            density = float(dc.sum()) / float(m * m)
            wc_f = wc.astype(np.float64)
            wc_op = csr_matrix(wc_f) if density < 0.15 else wc_f
            u_null = np.sqrt(dc)
            u_null /= float(np.linalg.norm(u_null))

            def _matvec_l(v: Any) -> Any:
                return v - inv_s * (wc_op @ (inv_s * v))

            def _matvec_m(v: Any) -> Any:
                return _matvec_l(v) + 3.0 * u_null * float(np.dot(u_null, v))

            op_l = LinearOperator((m, m), matvec=_matvec_l, dtype=np.float64)
            op_m = LinearOperator((m, m), matvec=_matvec_m, dtype=np.float64)
            maxiter = max(5000, 10 * m)
            try:
                ev_hi = float(eigsh(op_l, k=1, which="LA", tol=1e-12, maxiter=maxiter, return_eigenvectors=False)[0])
                ev_lo = float(eigsh(op_m, k=1, which="SA", tol=1e-12, maxiter=maxiter, return_eigenvectors=False)[0])
                l_min_nz = min(l_min_nz, ev_lo)
                l_max = max(l_max, ev_hi)
            except Exception:
                lap = np.eye(m, dtype=np.float64) - (inv_s[:, None] * wc.astype(np.float64) * inv_s[None, :])
                eigs = np.linalg.eigvalsh(lap)
                nz = eigs[eigs > 1e-9]
                if nz.size > 0:
                    l_min_nz = min(l_min_nz, float(nz[0]))
                l_max = max(l_max, float(eigs[-1]))

    if not math.isfinite(l_min_nz):
        l_min_nz = 0.0
    fiedler = l_min_nz if n_comp == 1 else 0.0
    return {
        "lambda_min_nonzero": float(l_min_nz),
        "lambda_max": float(l_max),
        "fiedler_lambda2": float(fiedler),
        "num_components": int(n_comp),
    }


# ---------------------------------------------------------------------------
# Exact Feature Extraction Engine (NumPy / Torch / Pure-Stdlib Bitset)
# ---------------------------------------------------------------------------
def _exact_counts_from_observables(
    n: int,
    m_edges: int,
    dout_list: list[int],
    din_list: list[int],
    t7_edge_term: int,
    t9_val: int,
    t10_val: int,
    t11_val: int,
    t14_val: int,
    t15_val: int,
) -> tuple[dict[str, int], dict[str, int]]:
    """Convert exact integer observables into exact 3-poset (5) and 4-poset (16) counts."""
    c3 = sum(idg * od for idg, od in zip(din_list, dout_list))
    sum_c2_out = sum(od * (od - 1) // 2 for od in dout_list)
    sum_c2_in = sum(idg * (idg - 1) // 2 for idg in din_list)
    vee3 = sum_c2_out - c3
    lam3 = sum_c2_in - c3
    c2_plus_1 = m_edges * max(0, n - 2) - 2 * (vee3 + lam3) - 3 * c3
    a3 = math.comb(n, 3) - c2_plus_1 - lam3 - vee3 - c3

    p3_counts = {
        "P3_0": int(a3),
        "P3_1": int(c2_plus_1),
        "P3_2": int(lam3),
        "P3_3": int(vee3),
        "P3_4": int(c3),
    }

    if n < 4:
        return p3_counts, {pid: 0 for pid in P4_IDS}

    t_obs = [
        math.comb(n, 4),
        m_edges * math.comb(n - 2, 2),
        lam3 * (n - 3),
        vee3 * (n - 3),
        math.comb(m_edges, 2) - sum_c2_out - sum_c2_in - c3,
        c3 * (n - 3),
        sum(idg * (idg - 1) * (idg - 2) // 6 for idg in din_list),
        t7_edge_term - c3,
        sum(od * (od - 1) * (od - 2) // 6 for od in dout_list),
        t9_val,
        t10_val,
        t11_val,
        sum(od * (idg * (idg - 1) // 2) for od, idg in zip(dout_list, din_list)),
        sum(idg * (od * (od - 1) // 2) for od, idg in zip(dout_list, din_list)),
        t14_val,
        t15_val,
    ]
    c_p4 = _solve_p4_back_substitution(t_obs)
    p4_counts = {pid: int(cnt) for pid, cnt in zip(P4_IDS, c_p4)}
    return p3_counts, p4_counts


def _extract_core_stdlib(
    adj: Any,
    *,
    validate: bool,
    include_spectra: bool,
) -> dict[str, Any]:
    """100% pure-stdlib bitset exact feature extractor (zero NumPy/SciPy/Torch)."""
    mat = _to_py_binary_matrix(adj)
    n = len(mat)
    future = [0] * n
    past = [0] * n
    dout = [0] * n
    din = [0] * n
    for i in range(n):
        if validate and mat[i][i] != 0:
            raise OrderBaselineValidationError(f"Strict poset violation: self-loop at vertex {i}")
        row = mat[i]
        fm = 0
        od = 0
        bit_i = 1 << i
        for j in range(n):
            if row[j]:
                if validate and mat[j][i]:
                    raise OrderBaselineValidationError(
                        f"Strict poset violation: symmetric 2-cycle ({i}, {j})"
                    )
                fm |= 1 << j
                past[j] |= bit_i
                od += 1
                din[j] += 1
        future[i] = fm
        dout[i] = od

    if validate:
        for i in range(n):
            fi = future[i]
            rem = fi
            while rem:
                lsb = rem & -rem
                k = lsb.bit_length() - 1
                if future[k] & ~fi:
                    raise OrderBaselineValidationError(
                        f"Strict poset violation: transitivity failed from vertex {i} via {k}"
                    )
                rem ^= lsb

    m_edges = sum(dout)
    interval_counts = [0, 0, 0, 0, 0]
    links_adj = [[0] * n for _ in range(n)] if include_spectra else None
    t14_val = 0
    t7_edge_term = 0
    e_out = [0] * n
    e_in = [0] * n

    for i in range(n):
        fi = future[i]
        if not fi:
            continue
        dout_i_m1 = dout[i] - 1
        acc_e_out = 0
        rem = fi
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            rem ^= lsb
            p_ij = (fi & past[j]).bit_count()
            if p_ij <= 4:
                interval_counts[p_ij] += 1
            if p_ij == 0 and links_adj is not None:
                links_adj[i][j] = 1
                links_adj[j][i] = 1
            if p_ij >= 2:
                t14_val += p_ij * (p_ij - 1) // 2
            t7_edge_term += dout_i_m1 * (din[j] - 1)
            acc_e_out += dout[j]
            e_in[j] += din[i]
        e_out[i] = acc_e_out

    t9_val = sum(e_in[v] * (din[v] - 2) for v in range(n))
    t10_val = sum(e_out[v] * (dout[v] - 2) for v in range(n))
    t15_val = sum(din[v] * e_out[v] for v in range(n))

    t11_val = 0
    for a in range(n):
        fa = future[a]
        if not fa:
            continue
        for b in range(a + 1, n):
            u_ab = (fa & future[b]).bit_count()
            if u_ab >= 2:
                t11_val += u_ab * (u_ab - 1) // 2

    p3_counts, p4_counts = _exact_counts_from_observables(
        n=n,
        m_edges=m_edges,
        dout_list=dout,
        din_list=din,
        t7_edge_term=t7_edge_term,
        t9_val=t9_val,
        t10_val=t10_val,
        t11_val=t11_val,
        t14_val=t14_val,
        t15_val=t15_val,
    )

    if include_spectra:
        comp_adj = [[1 if (mat[i][j] or mat[j][i]) else 0 for j in range(n)] for i in range(n)]
        comp_spec = _laplacian_extremes_stdlib(comp_adj)
        hasse_spec = _laplacian_extremes_stdlib(links_adj if links_adj is not None else [])
    else:
        comp_spec = {"lambda_min_nonzero": 0.0, "lambda_max": 0.0, "fiedler_lambda2": 0.0, "num_components": 0}
        hasse_spec = {"lambda_min_nonzero": 0.0, "lambda_max": 0.0, "fiedler_lambda2": 0.0, "num_components": 0}

    return _assemble_feature_record(
        n=n,
        m_edges=m_edges,
        dout=dout,
        din=din,
        p3_counts=p3_counts,
        p4_counts=p4_counts,
        interval_counts=interval_counts,
        comp_spec=comp_spec,
        hasse_spec=hasse_spec,
        backend_used="stdlib",
    )


def _extract_core_numpy(
    adj: Any,
    np: Any,
    *,
    validate: bool,
    include_spectra: bool,
    use_torch_mm: bool = False,
) -> dict[str, Any]:
    """Exact BLAS/Torch matrix-multiplication feature extractor (O(N^omega) for all 16 4-posets)."""
    a = _to_numpy_binary_matrix(adj, np)
    n = int(a.shape[0])
    if validate and n > 0:
        if bool(np.any(np.diag(a) != 0)):
            raise OrderBaselineValidationError("Strict poset violation: self-loop on diagonal")
        if bool(np.any((a != 0) & (a.T != 0))):
            raise OrderBaselineValidationError("Strict poset violation: symmetric 2-cycle found")

    if n == 0:
        zero_spec = {"lambda_min_nonzero": 0.0, "lambda_max": 0.0, "fiedler_lambda2": 0.0, "num_components": 0}
        return _assemble_feature_record(
            n=0,
            m_edges=0,
            dout=[],
            din=[],
            p3_counts={pid: 0 for pid in P3_IDS},
            p4_counts={pid: 0 for pid in P4_IDS},
            interval_counts=[0, 0, 0, 0, 0],
            comp_spec=zero_spec,
            hasse_spec=zero_spec,
            backend_used="torch" if use_torch_mm else "numpy",
        )

    dout = a.sum(axis=1, dtype=np.int64)
    din = a.sum(axis=0, dtype=np.int64)
    m_edges = int(dout.sum())

    # Exact integer matrix products P = A @ A and U = A @ A^T:
    # For N <= 8192 every entry lies in [0, N] << 2^24 (exact in IEEE-754 float32).
    torch_mod = _try_import_torch() if use_torch_mm else None
    backend_used = "numpy"
    if torch_mod is not None:
        device = "cuda" if torch_mod.cuda.is_available() else "cpu"
        # Use FP64 on PyTorch so CUDA TF32 can never round exact integer dot products.
        at = torch_mod.as_tensor(a, dtype=torch_mod.float64, device=device)
        p_arr = torch_mod.round(at @ at).to(torch_mod.int64).cpu().numpy()
        u_arr = torch_mod.round(at @ at.T).to(torch_mod.int64).cpu().numpy()
        backend_used = f"torch_{device}"
    else:
        dt = np.float32 if n <= 8192 else np.float64
        af = a.astype(dt)
        p_arr = np.rint(af @ af).astype(np.int64)
        u_arr = np.rint(af @ af.T).astype(np.int64)

    if validate and bool(np.any((p_arr > 0) & (a == 0))):
        raise OrderBaselineValidationError(
            "Strict poset violation: relation is not transitive (i < k < j without i < j)"
        )

    # Exact Alexandrov interval counts N_0..N_4 over all comparable pairs A[i, j] == 1
    a_mask = a != 0
    interval_sizes = p_arr[a_mask]
    interval_counts = [int(np.count_nonzero(interval_sizes == k)) for k in range(5)]

    # Exact matrix-vector products in FP64 (max entry <= N^2 << 2^53) -> exact Python ints
    af64 = a.astype(np.float64)
    dout_f = dout.astype(np.float64)
    din_f = din.astype(np.float64)
    e_out_arr = np.rint(af64 @ dout_f).astype(np.int64)
    e_in_arr = np.rint(af64.T @ din_f).astype(np.int64)
    t7_vec = np.rint(af64 @ (din_f - 1.0)).astype(np.int64)

    dout_list = [int(x) for x in dout.tolist()]
    din_list = [int(x) for x in din.tolist()]
    e_out_list = [int(x) for x in e_out_arr.tolist()]
    e_in_list = [int(x) for x in e_in_arr.tolist()]
    t7_vec_list = [int(x) for x in t7_vec.tolist()]

    t7_edge_term = sum((od - 1) * tv for od, tv in zip(dout_list, t7_vec_list))
    t9_val = sum(ei * (idg - 2) for ei, idg in zip(e_in_list, din_list))
    t10_val = sum(eo * (od - 2) for eo, od in zip(e_out_list, dout_list))
    t15_val = sum(idg * eo for idg, eo in zip(din_list, e_out_list))

    # T[14] = sum comb(P[i,j], 2); T[11] = (sum_{a,b} comb(U[a,b],2) - sum_a comb(dout[a],2)) / 2
    t14_val = int(np.sum((interval_sizes * (interval_sizes - 1)) // 2, dtype=np.int64))
    u_c2_all = int(np.sum((u_arr * (u_arr - 1)) // 2, dtype=np.int64))
    diag_c2 = sum(od * (od - 1) // 2 for od in dout_list)
    t11_val = (u_c2_all - diag_c2) // 2

    p3_counts, p4_counts = _exact_counts_from_observables(
        n=n,
        m_edges=m_edges,
        dout_list=dout_list,
        din_list=din_list,
        t7_edge_term=t7_edge_term,
        t9_val=t9_val,
        t10_val=t10_val,
        t11_val=t11_val,
        t14_val=t14_val,
        t15_val=t15_val,
    )

    if include_spectra:
        comp_w = np.bitwise_or(a, a.T)
        links_dir = (a_mask & (p_arr == 0)).astype(np.uint8)
        hasse_w = np.bitwise_or(links_dir, links_dir.T)
        comp_spec = compute_normalized_laplacian_spectrum_extremes(comp_w, use_numpy=True)
        hasse_spec = compute_normalized_laplacian_spectrum_extremes(hasse_w, use_numpy=True)
    else:
        comp_spec = {"lambda_min_nonzero": 0.0, "lambda_max": 0.0, "fiedler_lambda2": 0.0, "num_components": 0}
        hasse_spec = {"lambda_min_nonzero": 0.0, "lambda_max": 0.0, "fiedler_lambda2": 0.0, "num_components": 0}

    return _assemble_feature_record(
        n=n,
        m_edges=m_edges,
        dout=dout_list,
        din=din_list,
        p3_counts=p3_counts,
        p4_counts=p4_counts,
        interval_counts=interval_counts,
        comp_spec=comp_spec,
        hasse_spec=hasse_spec,
        backend_used=backend_used,
    )


def _assemble_feature_record(
    *,
    n: int,
    m_edges: int,
    dout: Sequence[int],
    din: Sequence[int],
    p3_counts: dict[str, int],
    p4_counts: dict[str, int],
    interval_counts: Sequence[int],
    comp_spec: dict[str, Any],
    hasse_spec: dict[str, Any],
    backend_used: str,
) -> dict[str, Any]:
    """Assemble standardized permutation-invariant feature record with exact counts & normalized ratios."""
    c2_total = math.comb(n, 2)
    c3_total = math.comb(n, 3)
    c4_total = math.comb(n, 4)

    # Conservation invariants (fail closed on any internal arithmetic discrepancy)
    if sum(p3_counts.values()) != c3_total or any(v < 0 for v in p3_counts.values()):
        raise OrderBaselineValidationError(
            f"Internal 3-poset count conservation error: sum={sum(p3_counts.values())} != comb({n},3)={c3_total}"
        )
    if sum(p4_counts.values()) != c4_total or any(v < 0 for v in p4_counts.values()):
        raise OrderBaselineValidationError(
            f"Internal 4-poset count conservation error: sum={sum(p4_counts.values())} != comb({n},4)={c4_total}"
        )

    pair_fraction = (float(m_edges) / float(c2_total)) if c2_total > 0 else 0.0
    d_mm = invert_myrheim_meyer_dim(pair_fraction) if c2_total > 0 else 0.0
    links_per_event = (float(interval_counts[0]) / float(n)) if n > 0 else 0.0
    s_quarter = compute_cone_root_s14(dout, din)

    p3_fracs = {pid: (float(p3_counts[pid]) / float(c3_total) if c3_total > 0 else 0.0) for pid in P3_IDS}
    p4_fracs = {pid: (float(p4_counts[pid]) / float(c4_total) if c4_total > 0 else 0.0) for pid in P4_IDS}
    interval_dict = {f"N_{k}": int(interval_counts[k]) for k in range(5)}
    interval_ratios = {
        f"n{k}_ratio": (float(interval_counts[k]) / float(c2_total) if c2_total > 0 else 0.0)
        for k in range(5)
    }

    scalars: dict[str, float] = {
        "n_elements": float(n),
        "pair_fraction": float(pair_fraction),
        "myrheim_meyer_dim": float(d_mm),
        "links_per_event": float(links_per_event),
        "s_quarter": float(s_quarter),
        **{f"{pid.lower()}_frac": p3_fracs[pid] for pid in P3_IDS},
        **{f"{pid.lower()}_frac": p4_fracs[pid] for pid in P4_IDS},
        **interval_ratios,
        "comp_laplacian_lambda2": float(comp_spec["lambda_min_nonzero"]),
        "comp_laplacian_lambda_max": float(comp_spec["lambda_max"]),
        "hasse_laplacian_lambda2": float(hasse_spec["lambda_min_nonzero"]),
        "hasse_laplacian_lambda_max": float(hasse_spec["lambda_max"]),
    }

    return {
        "schema": SCHEMA_R8_ORDER_BASELINES,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "epistemic_banner": EPISTEMIC_BANNER,
        "backend": backend_used,
        "n_elements": int(n),
        "n_comparable_pairs": int(m_edges),
        **{k: v for k, v in scalars.items() if k != "n_elements"},
        "p3_counts": p3_counts,
        "p3_fracs": p3_fracs,
        "p4_counts": p4_counts,
        "p4_fracs": p4_fracs,
        "interval_counts": interval_dict,
        "interval_ratios": interval_ratios,
        "comp_fiedler_lambda2": float(comp_spec["fiedler_lambda2"]),
        "comp_num_components": int(comp_spec["num_components"]),
        "hasse_fiedler_lambda2": float(hasse_spec["fiedler_lambda2"]),
        "hasse_num_components": int(hasse_spec["num_components"]),
        "scalars": scalars,
        "feature_names": list(FULL_FEATURE_NAMES),
        "feature_vector": [scalars[name] for name in FULL_FEATURE_NAMES],
        "trivial_vector": [scalars[name] for name in TRIVIAL_FEATURE_NAMES],
        "pattern_vector": [scalars[name] for name in PATTERN_FEATURE_NAMES],
    }


def extract_poset_features(
    adj: Any,
    *,
    validate: bool = True,
    include_spectra: bool = True,
    backend: str = "auto",
) -> dict[str, Any]:
    """Extract the complete strictly permutation-invariant feature suite from a finite strict poset `adj`."""
    if backend not in ("auto", "numpy", "stdlib", "torch"):
        raise OrderBaselineValidationError(f"Unknown backend {backend!r}; expected auto|numpy|stdlib|torch")
    if backend == "stdlib":
        return _extract_core_stdlib(adj, validate=validate, include_spectra=include_spectra)
    np = _try_import_numpy()
    if np is None:
        if backend in ("numpy", "torch"):
            raise OrderBaselineValidationError(f"Requested backend {backend!r} requires numpy")
        return _extract_core_stdlib(adj, validate=validate, include_spectra=include_spectra)
    if backend == "torch":
        if _try_import_torch() is None:
            raise OrderBaselineValidationError("Requested backend 'torch' requires torch")
        return _extract_core_numpy(adj, np, validate=validate, include_spectra=include_spectra, use_torch_mm=True)
    return _extract_core_numpy(adj, np, validate=validate, include_spectra=include_spectra, use_torch_mm=False)


def trivial_features_only(adj_or_record: Any) -> dict[str, float]:
    """Return ONLY the 3 trivial baseline features `(n_elements, pair_fraction, links_per_event)`."""
    if isinstance(adj_or_record, Mapping) and "scalars" in adj_or_record:
        scalars = adj_or_record["scalars"]
        return {name: float(scalars[name]) for name in TRIVIAL_FEATURE_NAMES}
    rec = extract_poset_features(adj_or_record, validate=True, include_spectra=False)
    scalars = rec["scalars"]
    return {name: float(scalars[name]) for name in TRIVIAL_FEATURE_NAMES}


def select_feature_matrix(
    records: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str] = FULL_FEATURE_NAMES,
) -> list[list[float]]:
    """Extract a 2D feature matrix in exact `feature_names` column order from feature records."""
    names = tuple(feature_names)
    rows: list[list[float]] = []
    for idx, rec in enumerate(records):
        src = rec["scalars"] if "scalars" in rec else rec
        row: list[float] = []
        for name in names:
            if name not in src:
                raise OrderBaselineValidationError(f"Record {idx} missing feature {name!r}")
            val = float(src[name])
            if not math.isfinite(val):
                raise OrderBaselineValidationError(f"Non-finite feature {name!r}={val!r} in record {idx}")
            row.append(val)
        rows.append(row)
    return rows


def extract_feature_matrix(
    posets: Sequence[Any],
    *,
    feature_names: Sequence[str] = FULL_FEATURE_NAMES,
    include_spectra: bool = True,
    backend: str = "auto",
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    """Extract features for a batch of posets, returning `(X, records)`."""
    records = [
        extract_poset_features(adj, validate=True, include_spectra=include_spectra, backend=backend)
        for adj in posets
    ]
    return select_feature_matrix(records, feature_names=feature_names), records


# ---------------------------------------------------------------------------
# Fail-Closed Guards: Permutation Invariance, Split Disjointness & Trivial Check
# ---------------------------------------------------------------------------
def permute_poset(adj: Any, perm: Sequence[int]) -> list[list[int]]:
    """Apply vertex permutation `perm` so `out[i][j] == adj[perm[i]][perm[j]]`."""
    mat = _to_py_binary_matrix(adj)
    n = len(mat)
    if len(perm) != n or sorted(int(x) for x in perm) != list(range(n)):
        raise OrderBaselineValidationError(f"Invalid permutation of length {len(perm)} for N={n}")
    return [[mat[perm[i]][perm[j]] for j in range(n)] for i in range(n)]


def _normalize_rng(rng: Any | None) -> random.Random:
    if rng is None:
        return random.Random(20270101)
    if isinstance(rng, random.Random):
        return rng
    if isinstance(rng, int):
        return random.Random(int(rng))
    # Support numpy.random.Generator by deriving a deterministic seed
    if hasattr(rng, "integers"):
        return random.Random(int(rng.integers(0, (1 << 63) - 1)))
    raise OrderBaselineValidationError(f"Unsupported rng type: {type(rng).__name__}")


def _flatten_numeric_output(out: Any) -> dict[str, float]:
    """Flatten extractor output (record dict, flat scalar dict, or numeric sequence) to `{key: float}`."""
    if isinstance(out, Mapping):
        if "scalars" in out and isinstance(out["scalars"], Mapping):
            src = out["scalars"]
        else:
            src = out
        flat: dict[str, float] = {}
        for k, v in src.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                flat[str(k)] = float(v)
        if not flat:
            raise OrderBaselineValidationError("Extractor returned mapping with no numeric features")
        return flat
    if hasattr(out, "tolist"):
        seq = out.tolist()
    elif isinstance(out, (list, tuple)):
        seq = list(out)
    else:
        raise OrderBaselineValidationError(f"Unsupported extractor output type: {type(out).__name__}")
    return {f"f{i}": float(v) for i, v in enumerate(seq)}


def assert_permutation_invariant(
    extractor: Callable[[Any], Any],
    adj: Any,
    rng: Any | None = None,
    *,
    n_trials: int = 5,
    tol: float = DEFAULT_PERM_INVARIANCE_TOL,
) -> dict[str, Any]:
    """Fail-closed guard verifying `max |extractor(P A P^T) - extractor(A)| < tol` under random shuffles."""
    if n_trials < 1:
        raise OrderBaselineValidationError(f"n_trials must be >= 1, got {n_trials}")
    if tol <= 0.0 or not math.isfinite(tol):
        raise OrderBaselineValidationError(f"tol must be finite and positive, got {tol}")
    mat = _to_py_binary_matrix(adj)
    n = validate_strict_poset(mat, check_transitivity=True)
    py_rng = _normalize_rng(rng)

    base = _flatten_numeric_output(extractor(mat))
    for k, v in base.items():
        if not math.isfinite(v):
            raise OrderBaselineValidationError(f"Base feature {k!r} is non-finite: {v!r}")

    max_abs_diff = 0.0
    worst_feature = ""
    for trial in range(n_trials):
        perm = list(range(n))
        if n >= 2:
            py_rng.shuffle(perm)
            if perm == list(range(n)):
                perm[0], perm[1] = perm[1], perm[0]
        p_mat = permute_poset(mat, perm)
        cand = _flatten_numeric_output(extractor(p_mat))
        if set(cand.keys()) != set(base.keys()):
            raise OrderBaselineValidationError(
                f"Permutation invariance FAILED on trial {trial}: feature key mismatch"
            )
        for k, v0 in base.items():
            v1 = cand[k]
            if not math.isfinite(v1):
                raise OrderBaselineValidationError(
                    f"Permutation invariance FAILED on trial {trial}: non-finite {k!r}={v1!r}"
                )
            diff = abs(v1 - v0)
            if diff > max_abs_diff:
                max_abs_diff = diff
                worst_feature = k

    if max_abs_diff >= tol:
        raise OrderBaselineValidationError(
            f"Permutation invariance FAILED: max_abs_diff={max_abs_diff:.3e} >= tol={tol:.3e} "
            f"(worst_feature={worst_feature!r})"
        )
    return {
        "passed": True,
        "n_elements": n,
        "n_trials": int(n_trials),
        "tol": float(tol),
        "max_abs_diff": float(max_abs_diff),
        "worst_feature": worst_feature,
    }


def assert_disjoint_splits(
    train_ids: Sequence[Any],
    test_ids: Sequence[Any],
    *,
    context: str = "train_test_split",
) -> dict[str, Any]:
    """Fail-closed guard ensuring train and test splits are non-empty and strictly disjoint."""
    if len(train_ids) == 0 or len(test_ids) == 0:
        raise OrderBaselineValidationError(
            f"Split validation FAILED ({context}): empty split (n_train={len(train_ids)}, n_test={len(test_ids)})"
        )
    train_set = set(train_ids)
    test_set = set(test_ids)
    overlap = train_set & test_set
    if overlap:
        sample = sorted(repr(x) for x in list(overlap)[:5])
        raise OrderBaselineValidationError(
            f"Train/test leakage detected in {context}: {len(overlap)} overlapping IDs (e.g. {sample})"
        )
    return {
        "passed": True,
        "context": context,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "n_overlap": 0,
    }


def assert_trivial_features_only(feature_names: Sequence[str]) -> dict[str, Any]:
    """Fail-closed guard ensuring trivial control sees strictly `(n_elements, pair_fraction, links_per_event)`."""
    given = tuple(str(x) for x in feature_names)
    allowed = set(TRIVIAL_FEATURE_NAMES)
    extra = [f for f in given if f not in allowed]
    if extra or len(given) == 0:
        raise OrderBaselineValidationError(
            f"Trivial feature control contaminated: disallowed features={extra!r}, given={given!r}"
        )
    return {"passed": True, "feature_names": list(given)}


# ---------------------------------------------------------------------------
# Linear Algebra Helpers & Train-Only Standardization (Stdlib + Optional NumPy)
# ---------------------------------------------------------------------------
def _validate_x_matrix(x: Sequence[Sequence[float]]) -> list[list[float]]:
    if hasattr(x, "tolist"):
        raw = x.tolist()
    else:
        raw = list(x)
    if not raw:
        raise OrderBaselineValidationError("Feature matrix X must be non-empty")
    p = len(raw[0])
    if p == 0:
        raise OrderBaselineValidationError("Feature matrix X must have >= 1 column")
    out: list[list[float]] = []
    for i, row in enumerate(raw):
        if len(row) != p:
            raise OrderBaselineValidationError(f"Ragged feature matrix at row {i}: expected {p}, got {len(row)}")
        frow = [float(v) for v in row]
        if any(not math.isfinite(v) for v in frow):
            raise OrderBaselineValidationError(f"Non-finite value in feature matrix row {i}")
        out.append(frow)
    return out


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    """Solve `A x = b` with partial pivoting (NumPy if available, pure-stdlib Gaussian elimination fallback)."""
    np = _try_import_numpy()
    if np is not None:
        a_np = np.asarray(a_mat, dtype=np.float64)
        b_np = np.asarray(b_vec, dtype=np.float64)
        try:
            sol = np.linalg.solve(a_np, b_np)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(a_np, b_np, rcond=None)
        return [float(v) for v in sol.tolist()]

    n = len(b_vec)
    aug = [a_mat[i][:] + [float(b_vec[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-15:
            aug[piv][col] = 1e-15
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        row_c = aug[col]
        for j in range(col, n + 1):
            row_c[j] /= diag
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            if fac != 0.0:
                row_r = aug[r]
                for j in range(col, n + 1):
                    row_r[j] -= fac * row_c[j]
    return [aug[i][n] for i in range(n)]


class StandardScaler:
    """Zero-dependency train-only feature standardizer with zero-variance protection."""

    def __init__(self) -> None:
        self.mean_: list[float] = []
        self.std_: list[float] = []
        self.n_samples_fit_: int = 0
        self.is_fitted_: bool = False

    def fit(self, x_train: Sequence[Sequence[float]]) -> StandardScaler:
        mat = _validate_x_matrix(x_train)
        n = len(mat)
        p = len(mat[0])
        means = [math.fsum(mat[i][j] for i in range(n)) / float(n) for j in range(p)]
        stds: list[float] = []
        for j in range(p):
            mu = means[j]
            var = math.fsum((mat[i][j] - mu) ** 2 for i in range(n)) / float(n)
            sd = math.sqrt(max(0.0, var))
            stds.append(sd if sd >= 1e-12 else 1.0)
        self.mean_ = means
        self.std_ = stds
        self.n_samples_fit_ = n
        self.is_fitted_ = True
        return self

    def transform(self, x: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.is_fitted_:
            raise OrderBaselineValidationError("StandardScaler.transform called before fit")
        mat = _validate_x_matrix(x)
        p = len(self.mean_)
        if len(mat[0]) != p:
            raise OrderBaselineValidationError(
                f"Feature dimension mismatch in StandardScaler: expected {p}, got {len(mat[0])}"
            )
        means = self.mean_
        stds = self.std_
        return [[(row[j] - means[j]) / stds[j] for j in range(p)] for row in mat]

    def fit_transform(self, x_train: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(x_train).transform(x_train)


def assert_scaler_fit_on_train_only(
    scaler: StandardScaler,
    x_train: Sequence[Sequence[float]],
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Fail-closed guard verifying `scaler` statistics match `x_train` strictly (zero test leakage)."""
    if not scaler.is_fitted_:
        raise OrderBaselineValidationError("Scaler is not fitted")
    ref = StandardScaler().fit(x_train)
    if len(scaler.mean_) != len(ref.mean_):
        raise OrderBaselineValidationError(
            f"Scaler dimension mismatch: {len(scaler.mean_)} vs {len(ref.mean_)}"
        )
    max_mean_diff = max(abs(a - b) for a, b in zip(scaler.mean_, ref.mean_))
    max_std_diff = max(abs(a - b) for a, b in zip(scaler.std_, ref.std_))
    if max_mean_diff > tol or max_std_diff > tol:
        raise OrderBaselineValidationError(
            f"Scaler leakage detected: mean_diff={max_mean_diff:.3e}, std_diff={max_std_diff:.3e} > tol={tol:.3e}"
        )
    return {
        "passed": True,
        "max_mean_diff": float(max_mean_diff),
        "max_std_diff": float(max_std_diff),
    }


# ---------------------------------------------------------------------------
# Simple Interpretable Model 1: L2-Regularized Logistic Regression (Binary + Multiclass)
# ---------------------------------------------------------------------------
def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _log1pexp(z: float) -> float:
    if z > 35.0:
        return z
    if z < -35.0:
        return math.exp(z)
    return math.log1p(math.exp(z))


class LogisticRegressionL2:
    """L2-regularized binary & multinomial logistic regression (Newton-IRLS / L-BFGS, zero sklearn)."""

    def __init__(
        self,
        *,
        l2: float = 1e-2,
        max_iter: int = 100,
        tol: float = 1e-9,
        standardize: bool = True,
    ) -> None:
        if l2 < 0.0 or not math.isfinite(l2):
            raise OrderBaselineValidationError(f"l2 must be finite and >= 0, got {l2}")
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.standardize = bool(standardize)
        self.scaler_: StandardScaler | None = None
        self.classes_: list[Any] = []
        self.weights_: list[list[float]] = []  # shape (1, p) for binary; (K, p) for multiclass
        self.bias_: list[float] = []           # shape (1,) for binary; (K,) for multiclass
        self.n_iter_: int = 0
        self.is_fitted_: bool = False

    def _prep_x(self, x: Sequence[Sequence[float]], *, fit: bool) -> list[list[float]]:
        if self.standardize:
            if fit:
                self.scaler_ = StandardScaler().fit(x)
            assert self.scaler_ is not None
            return self.scaler_.transform(x)
        return _validate_x_matrix(x)

    def fit(self, x_train: Sequence[Sequence[float]], y_train: Sequence[Any]) -> LogisticRegressionL2:
        xs = self._prep_x(x_train, fit=True)
        n = len(xs)
        if len(y_train) != n:
            raise OrderBaselineValidationError(f"Length mismatch: len(X)={n} vs len(y)={len(y_train)}")
        classes = sorted(set(y_train))
        if len(classes) < 2:
            raise OrderBaselineValidationError(f"LogisticRegressionL2 requires >= 2 classes, got {classes!r}")
        self.classes_ = classes
        p = len(xs[0])

        if len(classes) == 2:
            c_pos = classes[1]
            y_bin = [1.0 if y == c_pos else 0.0 for y in y_train]
            self._fit_binary_newton(xs, y_bin, p)
        else:
            c_to_idx = {c: i for i, c in enumerate(classes)}
            y_idx = [c_to_idx[y] for y in y_train]
            self._fit_multiclass_lbfgs(xs, y_idx, p, len(classes))
        self.is_fitted_ = True
        return self

    def _fit_binary_newton(self, xs: list[list[float]], y: list[float], p: int) -> None:
        """Exact damped Newton-IRLS with Armijo backtracking (unpenalized intercept)."""
        n = len(xs)
        inv_n = 1.0 / float(n)
        lam = max(self.l2, 1e-12)
        theta = [0.0] * (p + 1)  # theta[:p] = w, theta[p] = b

        def loss_and_grad(th: list[float]) -> tuple[float, list[float], list[float]]:
            w = th[:p]
            b = th[p]
            loss = 0.5 * lam * math.fsum(wj * wj for wj in w)
            grad = [lam * wj for wj in w] + [0.0]
            probs: list[float] = []
            for i in range(n):
                row = xs[i]
                z = b + math.fsum(w[j] * row[j] for j in range(p))
                yi = y[i]
                loss += inv_n * (_log1pexp(z) - yi * z)
                pi = _sigmoid(z)
                probs.append(pi)
                diff = (pi - yi) * inv_n
                for j in range(p):
                    grad[j] += diff * row[j]
                grad[p] += diff
            return loss, grad, probs

        cur_loss, grad, probs = loss_and_grad(theta)
        iters = 0
        for it in range(1, self.max_iter + 1):
            iters = it
            gnorm = math.sqrt(math.fsum(g * g for g in grad))
            if gnorm <= self.tol:
                break
            # Build exact (p+1)x(p+1) Hessian
            hess = [[0.0] * (p + 1) for _ in range(p + 1)]
            for j in range(p):
                hess[j][j] = lam
            hess[p][p] = 1e-10
            for i in range(n):
                row = xs[i]
                wi = max(probs[i] * (1.0 - probs[i]), 1e-12) * inv_n
                for j in range(p):
                    wj = wi * row[j]
                    hj = hess[j]
                    for k in range(j, p):
                        hj[k] += wj * row[k]
                    hj[p] += wj
                hess[p][p] += wi
            for j in range(p + 1):
                for k in range(j + 1, p + 1):
                    hess[k][j] = hess[j][k]
            step = _solve_linear_system(hess, [-g for g in grad])
            directional = math.fsum(g * s for g, s in zip(grad, step))
            if directional >= 0.0:
                step = [-g for g in grad]
                directional = -gnorm * gnorm
            alpha = 1.0
            accepted = False
            for _ in range(30):
                cand = [t + alpha * s for t, s in zip(theta, step)]
                c_loss, c_grad, c_probs = loss_and_grad(cand)
                if c_loss <= cur_loss + 1e-4 * alpha * directional:
                    theta, cur_loss, grad, probs = cand, c_loss, c_grad, c_probs
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or alpha * math.sqrt(math.fsum(s * s for s in step)) <= 1e-13:
                break

        self.weights_ = [theta[:p]]
        self.bias_ = [theta[p]]
        self.n_iter_ = iters

    def _fit_multiclass_lbfgs(self, xs: list[list[float]], y_idx: list[int], p: int, k_cls: int) -> None:
        """L-BFGS (m=10) with Armijo backtracking for multinomial L2 softmax regression."""
        n = len(xs)
        inv_n = 1.0 / float(n)
        lam = max(self.l2, 1e-12)
        stride = p + 1
        dim = k_cls * stride
        theta = [0.0] * dim

        def loss_and_grad(th: list[float]) -> tuple[float, list[float]]:
            loss = 0.0
            grad = [0.0] * dim
            for c in range(k_cls):
                off = c * stride
                for j in range(p):
                    wcj = th[off + j]
                    loss += 0.5 * lam * wcj * wcj
                    grad[off + j] = lam * wcj
            for i in range(n):
                row = xs[i]
                logits = [
                    th[c * stride + p] + math.fsum(th[c * stride + j] * row[j] for j in range(p))
                    for c in range(k_cls)
                ]
                m_log = max(logits)
                exps = [math.exp(z - m_log) for z in logits]
                s_exp = math.fsum(exps)
                yi = y_idx[i]
                loss += inv_n * (m_log + math.log(s_exp) - logits[yi])
                for c in range(k_cls):
                    pc = exps[c] / s_exp
                    diff = (pc - (1.0 if c == yi else 0.0)) * inv_n
                    off = c * stride
                    for j in range(p):
                        grad[off + j] += diff * row[j]
                    grad[off + p] += diff
            return loss, grad

        cur_loss, grad = loss_and_grad(theta)
        s_hist: list[list[float]] = []
        y_hist: list[list[float]] = []
        rho_hist: list[float] = []
        m_mem = 10
        iters = 0

        for it in range(1, max(self.max_iter, 150) + 1):
            iters = it
            gnorm = math.sqrt(math.fsum(g * g for g in grad))
            if gnorm <= self.tol:
                break
            q = grad[:]
            alphas: list[float] = []
            for sk, yk, rk in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
                ak = rk * math.fsum(si * qi for si, qi in zip(sk, q))
                alphas.append(ak)
                q = [qi - ak * yi for qi, yi in zip(q, yk)]
            if s_hist:
                sy = math.fsum(si * yi for si, yi in zip(s_hist[-1], y_hist[-1]))
                yy = math.fsum(yi * yi for yi in y_hist[-1])
                gamma = sy / max(yy, 1e-18)
            else:
                gamma = 1.0 / max(gnorm, 1.0)
            r = [gamma * qi for qi in q]
            for sk, yk, rk, ak in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
                beta = rk * math.fsum(yi * ri for yi, ri in zip(yk, r))
                r = [ri + sk[idx] * (ak - beta) for idx, ri in enumerate(r)]
            step = [-ri for ri in r]
            directional = math.fsum(g * s for g, s in zip(grad, step))
            if directional >= 0.0:
                step = [-g for g in grad]
                directional = -gnorm * gnorm
            alpha = 1.0
            accepted = False
            for _ in range(30):
                cand = [t + alpha * s for t, s in zip(theta, step)]
                c_loss, c_grad = loss_and_grad(cand)
                if c_loss <= cur_loss + 1e-4 * alpha * directional:
                    sk = [c - t for c, t in zip(cand, theta)]
                    yk = [cg - g for cg, g in zip(c_grad, grad)]
                    sy = math.fsum(a * b for a, b in zip(sk, yk))
                    if sy > 1e-15:
                        if len(s_hist) >= m_mem:
                            s_hist.pop(0)
                            y_hist.pop(0)
                            rho_hist.pop(0)
                        s_hist.append(sk)
                        y_hist.append(yk)
                        rho_hist.append(1.0 / sy)
                    theta, cur_loss, grad = cand, c_loss, c_grad
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        self.weights_ = [theta[c * stride : c * stride + p] for c in range(k_cls)]
        self.bias_ = [theta[c * stride + p] for c in range(k_cls)]
        self.n_iter_ = iters

    def predict_proba(self, x: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.is_fitted_:
            raise OrderBaselineValidationError("LogisticRegressionL2.predict_proba called before fit")
        xs = self._prep_x(x, fit=False)
        p = len(self.weights_[0])
        if len(self.classes_) == 2:
            w = self.weights_[0]
            b = self.bias_[0]
            out: list[list[float]] = []
            for row in xs:
                p1 = _sigmoid(b + math.fsum(w[j] * row[j] for j in range(p)))
                out.append([1.0 - p1, p1])
            return out
        k_cls = len(self.classes_)
        out_m: list[list[float]] = []
        for row in xs:
            logits = [
                self.bias_[c] + math.fsum(self.weights_[c][j] * row[j] for j in range(p))
                for c in range(k_cls)
            ]
            ml = max(logits)
            exps = [math.exp(z - ml) for z in logits]
            se = math.fsum(exps)
            out_m.append([e / se for e in exps])
        return out_m

    def predict(self, x: Sequence[Sequence[float]]) -> list[Any]:
        probs = self.predict_proba(x)
        return [self.classes_[max(range(len(pr)), key=lambda idx: pr[idx])] for pr in probs]

    def score(self, x: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        preds = self.predict(x)
        if len(preds) != len(y) or not y:
            raise OrderBaselineValidationError("Invalid label length for score")
        return sum(1 for a, b in zip(preds, y) if a == b) / float(len(y))

    def log_loss(self, x: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        probs = self.predict_proba(x)
        c_to_idx = {c: i for i, c in enumerate(self.classes_)}
        eps = 1e-15
        total = 0.0
        for pr, yi in zip(probs, y):
            p_true = max(eps, min(1.0 - eps, pr[c_to_idx[yi]]))
            total -= math.log(p_true)
        return total / float(len(y))

    def export_linear_rule(self, feature_names: Sequence[str] | None = None) -> dict[str, Any]:
        """Export interpretable weights mapped back to original (unstandardized) feature scale."""
        if not self.is_fitted_:
            raise OrderBaselineValidationError("Model is not fitted")
        p = len(self.weights_[0])
        names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(p)]
        if len(names) != p:
            raise OrderBaselineValidationError(f"Expected {p} feature names, got {len(names)}")
        raw_weights: list[dict[str, float]] = []
        raw_biases: list[float] = []
        for w, b in zip(self.weights_, self.bias_):
            if self.scaler_ is not None:
                rw = [w[j] / self.scaler_.std_[j] for j in range(p)]
                rb = b - math.fsum(rw[j] * self.scaler_.mean_[j] for j in range(p))
            else:
                rw = w[:]
                rb = b
            raw_weights.append({name: float(val) for name, val in zip(names, rw)})
            raw_biases.append(float(rb))
        return {
            "model": "LogisticRegressionL2",
            "classes": list(self.classes_),
            "weights_raw_scale": raw_weights,
            "bias_raw_scale": raw_biases,
            "l2": self.l2,
        }


# ---------------------------------------------------------------------------
# Simple Interpretable Model 2: Closed-Form L2 Ridge Regression (Dimension / Curvature)
# ---------------------------------------------------------------------------
class RidgeRegressionL2:
    """Exact closed-form L2-regularized linear regression (unpenalized intercept, zero sklearn)."""

    def __init__(self, *, l2: float = 1e-2, standardize: bool = True) -> None:
        if l2 < 0.0 or not math.isfinite(l2):
            raise OrderBaselineValidationError(f"l2 must be finite and >= 0, got {l2}")
        self.l2 = float(l2)
        self.standardize = bool(standardize)
        self.scaler_: StandardScaler | None = None
        self.weights_: list[float] = []
        self.bias_: float = 0.0
        self.is_fitted_: bool = False

    def fit(self, x_train: Sequence[Sequence[float]], y_train: Sequence[float]) -> RidgeRegressionL2:
        if self.standardize:
            self.scaler_ = StandardScaler().fit(x_train)
            xs = self.scaler_.transform(x_train)
        else:
            xs = _validate_x_matrix(x_train)
        n = len(xs)
        if len(y_train) != n:
            raise OrderBaselineValidationError(f"Length mismatch: len(X)={n} vs len(y)={len(y_train)}")
        ys = [float(v) for v in y_train]
        if any(not math.isfinite(v) for v in ys):
            raise OrderBaselineValidationError("Non-finite target value in y_train")
        p = len(xs[0])
        lam = max(self.l2, 1e-12) * float(n)
        ata = [[0.0] * (p + 1) for _ in range(p + 1)]
        aty = [0.0] * (p + 1)
        for j in range(p):
            ata[j][j] = lam
        for i in range(n):
            row = xs[i]
            yi = ys[i]
            for j in range(p):
                rj = row[j]
                aty[j] += rj * yi
                aj = ata[j]
                for k in range(j, p):
                    aj[k] += rj * row[k]
                aj[p] += rj
            aty[p] += yi
            ata[p][p] += 1.0
        for j in range(p + 1):
            for k in range(j + 1, p + 1):
                ata[k][j] = ata[j][k]
        sol = _solve_linear_system(ata, aty)
        self.weights_ = sol[:p]
        self.bias_ = sol[p]
        self.is_fitted_ = True
        return self

    def predict(self, x: Sequence[Sequence[float]]) -> list[float]:
        if not self.is_fitted_:
            raise OrderBaselineValidationError("RidgeRegressionL2.predict called before fit")
        xs = self.scaler_.transform(x) if self.scaler_ is not None else _validate_x_matrix(x)
        w = self.weights_
        b = self.bias_
        p = len(w)
        return [b + math.fsum(w[j] * row[j] for j in range(p)) for row in xs]

    def mae(self, x: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        preds = self.predict(x)
        return math.fsum(abs(p - float(t)) for p, t in zip(preds, y)) / float(len(y))

    def mse(self, x: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        preds = self.predict(x)
        return math.fsum((p - float(t)) ** 2 for p, t in zip(preds, y)) / float(len(y))

    def export_linear_rule(self, feature_names: Sequence[str] | None = None) -> dict[str, Any]:
        if not self.is_fitted_:
            raise OrderBaselineValidationError("Model is not fitted")
        p = len(self.weights_)
        names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(p)]
        if self.scaler_ is not None:
            rw = [self.weights_[j] / self.scaler_.std_[j] for j in range(p)]
            rb = self.bias_ - math.fsum(rw[j] * self.scaler_.mean_[j] for j in range(p))
        else:
            rw = self.weights_[:]
            rb = self.bias_
        return {
            "model": "RidgeRegressionL2",
            "weights_raw_scale": {name: float(val) for name, val in zip(names, rw)},
            "bias_raw_scale": float(rb),
            "l2": self.l2,
        }


# ---------------------------------------------------------------------------
# Simple Interpretable Model 3: Small CART Decision Tree (max_depth <= 4)
# ---------------------------------------------------------------------------
@dataclass
class _TreeNode:
    is_leaf: bool
    feature_idx: int = -1
    threshold: float = 0.0
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: float = 0.0
    class_probs: tuple[float, ...] = ()
    pred_class: Any = None
    n_samples: int = 0


class SmallDecisionTree:
    """Interpretable CART decision tree hard-capped at `max_depth <= 4` (Gini / MSE, zero sklearn)."""

    def __init__(
        self,
        *,
        task: str = "classification",
        max_depth: int = MAX_DECISION_TREE_DEPTH,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
    ) -> None:
        if task not in ("classification", "regression"):
            raise OrderBaselineValidationError(f"Unknown task {task!r}; expected classification|regression")
        if max_depth < 1 or max_depth > MAX_DECISION_TREE_DEPTH:
            raise OrderBaselineValidationError(
                f"SmallDecisionTree max_depth must lie in [1, {MAX_DECISION_TREE_DEPTH}], got {max_depth}"
            )
        self.task = task
        self.max_depth = int(max_depth)
        self.min_samples_split = max(2, int(min_samples_split))
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.classes_: list[Any] = []
        self.n_features_: int = 0
        self.root_: _TreeNode | None = None
        self.is_fitted_: bool = False

    def fit(self, x_train: Sequence[Sequence[float]], y_train: Sequence[Any]) -> SmallDecisionTree:
        xs = _validate_x_matrix(x_train)
        n = len(xs)
        if len(y_train) != n:
            raise OrderBaselineValidationError(f"Length mismatch: len(X)={n} vs len(y)={len(y_train)}")
        self.n_features_ = len(xs[0])
        indices = list(range(n))
        if self.task == "classification":
            self.classes_ = sorted(set(y_train))
            c_to_i = {c: idx for idx, c in enumerate(self.classes_)}
            y_enc = [c_to_i[y] for y in y_train]
            self.root_ = self._build_clf(xs, y_enc, indices, depth=0)
        else:
            y_flt = [float(y) for y in y_train]
            if any(not math.isfinite(v) for v in y_flt):
                raise OrderBaselineValidationError("Non-finite regression target in y_train")
            self.root_ = self._build_reg(xs, y_flt, indices, depth=0)
        self.is_fitted_ = True
        return self

    def _make_clf_leaf(self, y_enc: list[int], indices: list[int]) -> _TreeNode:
        k = len(self.classes_)
        counts = [0] * k
        for i in indices:
            counts[y_enc[i]] += 1
        n = len(indices)
        probs = tuple(c / float(n) for c in counts)
        best_c = max(range(k), key=lambda idx: counts[idx])
        return _TreeNode(
            is_leaf=True,
            class_probs=probs,
            pred_class=self.classes_[best_c],
            n_samples=n,
        )

    def _build_clf(self, xs: list[list[float]], y_enc: list[int], indices: list[int], depth: int) -> _TreeNode:
        n = len(indices)
        k = len(self.classes_)
        counts = [0] * k
        for i in indices:
            counts[y_enc[i]] += 1
        parent_gini = 1.0 - math.fsum((c / float(n)) ** 2 for c in counts)
        if depth >= self.max_depth or n < self.min_samples_split or parent_gini <= 1e-12:
            return self._make_clf_leaf(y_enc, indices)

        best_gain = 1e-12
        best_feat = -1
        best_thresh = 0.0
        min_leaf = self.min_samples_leaf

        for feat in range(self.n_features_):
            pairs = sorted((xs[i][feat], y_enc[i]) for i in indices)
            left_c = [0] * k
            right_c = counts[:]
            for pos in range(n - 1):
                xv, yv = pairs[pos]
                left_c[yv] += 1
                right_c[yv] -= 1
                n_left = pos + 1
                n_right = n - n_left
                if n_left < min_leaf or n_right < min_leaf:
                    continue
                next_x = pairs[pos + 1][0]
                if next_x <= xv + 1e-15:
                    continue
                g_left = 1.0 - math.fsum((c / float(n_left)) ** 2 for c in left_c)
                g_right = 1.0 - math.fsum((c / float(n_right)) ** 2 for c in right_c)
                weighted = (n_left * g_left + n_right * g_right) / float(n)
                gain = parent_gini - weighted
                if gain > best_gain + 1e-15:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = 0.5 * (xv + next_x)

        if best_feat < 0:
            return self._make_clf_leaf(y_enc, indices)
        left_idx = [i for i in indices if xs[i][best_feat] <= best_thresh]
        right_idx = [i for i in indices if xs[i][best_feat] > best_thresh]
        if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
            return self._make_clf_leaf(y_enc, indices)
        return _TreeNode(
            is_leaf=False,
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._build_clf(xs, y_enc, left_idx, depth + 1),
            right=self._build_clf(xs, y_enc, right_idx, depth + 1),
            n_samples=n,
        )

    def _build_reg(self, xs: list[list[float]], y_flt: list[float], indices: list[int], depth: int) -> _TreeNode:
        n = len(indices)
        total_sum = math.fsum(y_flt[i] for i in indices)
        total_sq = math.fsum(y_flt[i] * y_flt[i] for i in indices)
        mean_val = total_sum / float(n)
        parent_sse = max(0.0, total_sq - (total_sum * total_sum) / float(n))
        if depth >= self.max_depth or n < self.min_samples_split or parent_sse <= 1e-12:
            return _TreeNode(is_leaf=True, value=mean_val, n_samples=n)

        best_gain = 1e-12
        best_feat = -1
        best_thresh = 0.0
        min_leaf = self.min_samples_leaf

        for feat in range(self.n_features_):
            pairs = sorted((xs[i][feat], y_flt[i]) for i in indices)
            l_sum = 0.0
            l_sq = 0.0
            for pos in range(n - 1):
                xv, yv = pairs[pos]
                l_sum += yv
                l_sq += yv * yv
                n_left = pos + 1
                n_right = n - n_left
                if n_left < min_leaf or n_right < min_leaf:
                    continue
                next_x = pairs[pos + 1][0]
                if next_x <= xv + 1e-15:
                    continue
                r_sum = total_sum - l_sum
                r_sq = total_sq - l_sq
                sse_l = max(0.0, l_sq - (l_sum * l_sum) / float(n_left))
                sse_r = max(0.0, r_sq - (r_sum * r_sum) / float(n_right))
                gain = parent_sse - (sse_l + sse_r)
                if gain > best_gain + 1e-15:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = 0.5 * (xv + next_x)

        if best_feat < 0:
            return _TreeNode(is_leaf=True, value=mean_val, n_samples=n)
        left_idx = [i for i in indices if xs[i][best_feat] <= best_thresh]
        right_idx = [i for i in indices if xs[i][best_feat] > best_thresh]
        if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
            return _TreeNode(is_leaf=True, value=mean_val, n_samples=n)
        return _TreeNode(
            is_leaf=False,
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._build_reg(xs, y_flt, left_idx, depth + 1),
            right=self._build_reg(xs, y_flt, right_idx, depth + 1),
            n_samples=n,
        )

    def _traverse(self, row: Sequence[float]) -> _TreeNode:
        assert self.root_ is not None
        node = self.root_
        while not node.is_leaf:
            if row[node.feature_idx] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node

    def predict_proba(self, x: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.is_fitted_ or self.task != "classification":
            raise OrderBaselineValidationError("predict_proba requires a fitted classification tree")
        xs = _validate_x_matrix(x)
        return [list(self._traverse(row).class_probs) for row in xs]

    def predict(self, x: Sequence[Sequence[float]]) -> list[Any]:
        if not self.is_fitted_:
            raise OrderBaselineValidationError("SmallDecisionTree.predict called before fit")
        xs = _validate_x_matrix(x)
        if self.task == "classification":
            return [self._traverse(row).pred_class for row in xs]
        return [float(self._traverse(row).value) for row in xs]

    def score(self, x: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        preds = self.predict(x)
        return sum(1 for a, b in zip(preds, y) if a == b) / float(len(y))

    def mae(self, x: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        preds = self.predict(x)
        return math.fsum(abs(float(p) - float(t)) for p, t in zip(preds, y)) / float(len(y))

    def export_rule_tree(self, feature_names: Sequence[str] | None = None) -> dict[str, Any]:
        if not self.is_fitted_ or self.root_ is None:
            raise OrderBaselineValidationError("Tree is not fitted")
        names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(self.n_features_)]

        def _rec(node: _TreeNode) -> dict[str, Any]:
            if node.is_leaf:
                if self.task == "classification":
                    return {
                        "leaf": True,
                        "pred_class": node.pred_class,
                        "class_probs": list(node.class_probs),
                        "n_samples": node.n_samples,
                    }
                return {"leaf": True, "value": float(node.value), "n_samples": node.n_samples}
            assert node.left is not None and node.right is not None
            return {
                "leaf": False,
                "feature": names[node.feature_idx],
                "threshold": float(node.threshold),
                "n_samples": node.n_samples,
                "le": _rec(node.left),
                "gt": _rec(node.right),
            }

        return {"model": "SmallDecisionTree", "task": self.task, "max_depth": self.max_depth, "tree": _rec(self.root_)}


# ---------------------------------------------------------------------------
# Simple Interpretable Model 4: Small Boosted Stumps / Additive Trees (<= 16)
# ---------------------------------------------------------------------------
class BoostedStumpsEnsemble:
    """Small additive boosted-tree ensemble hard-capped at `<= 16` shallow trees (`max_depth <= 2`)."""

    def __init__(
        self,
        *,
        task: str = "binary",
        n_estimators: int = MAX_BOOSTED_ESTIMATORS,
        max_depth: int = 1,
        learning_rate: float = 0.25,
        leaf_l2: float = 1.0,
        min_samples_leaf: int = 2,
    ) -> None:
        if task not in ("binary", "regression"):
            raise OrderBaselineValidationError(f"Unknown task {task!r}; expected binary|regression")
        if n_estimators < 1 or n_estimators > MAX_BOOSTED_ESTIMATORS:
            raise OrderBaselineValidationError(
                f"BoostedStumpsEnsemble n_estimators must lie in [1, {MAX_BOOSTED_ESTIMATORS}], got {n_estimators}"
            )
        if max_depth < 1 or max_depth > MAX_BOOSTED_TREE_DEPTH:
            raise OrderBaselineValidationError(
                f"BoostedStumpsEnsemble max_depth must lie in [1, {MAX_BOOSTED_TREE_DEPTH}], got {max_depth}"
            )
        self.task = task
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.leaf_l2 = float(leaf_l2)
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.classes_: list[Any] = []
        self.base_score_: float = 0.0
        self.trees_: list[SmallDecisionTree] = []
        self.is_fitted_: bool = False

    def fit(self, x_train: Sequence[Sequence[float]], y_train: Sequence[Any]) -> BoostedStumpsEnsemble:
        xs = _validate_x_matrix(x_train)
        n = len(xs)
        if len(y_train) != n:
            raise OrderBaselineValidationError(f"Length mismatch: len(X)={n} vs len(y)={len(y_train)}")
        self.trees_ = []

        if self.task == "binary":
            classes = sorted(set(y_train))
            if len(classes) != 2:
                raise OrderBaselineValidationError(
                    f"Binary BoostedStumpsEnsemble requires exactly 2 classes, got {classes!r}"
                )
            self.classes_ = classes
            c_pos = classes[1]
            y_bin = [1.0 if y == c_pos else 0.0 for y in y_train]
            p_bar = max(1e-6, min(1.0 - 1e-6, math.fsum(y_bin) / float(n)))
            self.base_score_ = math.log(p_bar / (1.0 - p_bar))
            scores = [self.base_score_] * n
            for _ in range(self.n_estimators):
                probs = [_sigmoid(f) for f in scores]
                residuals = [yi - pi for yi, pi in zip(y_bin, probs)]
                tree = SmallDecisionTree(
                    task="regression",
                    max_depth=self.max_depth,
                    min_samples_split=max(2, 2 * self.min_samples_leaf),
                    min_samples_leaf=self.min_samples_leaf,
                ).fit(xs, residuals)
                # Newton leaf adjustment: gamma_leaf = sum(r_i) / (sum(p_i(1-p_i)) + leaf_l2)
                leaf_num: dict[int, float] = {}
                leaf_den: dict[int, float] = {}
                leaf_nodes: dict[int, _TreeNode] = {}
                for i in range(n):
                    leaf = tree._traverse(xs[i])
                    lid = id(leaf)
                    leaf_nodes[lid] = leaf
                    leaf_num[lid] = leaf_num.get(lid, 0.0) + residuals[i]
                    leaf_den[lid] = leaf_den.get(lid, 0.0) + probs[i] * (1.0 - probs[i])
                for lid, leaf in leaf_nodes.items():
                    leaf.value = leaf_num[lid] / (leaf_den[lid] + self.leaf_l2)
                for i in range(n):
                    scores[i] += self.learning_rate * tree._traverse(xs[i]).value
                self.trees_.append(tree)
        else:
            y_flt = [float(y) for y in y_train]
            self.base_score_ = math.fsum(y_flt) / float(n)
            scores = [self.base_score_] * n
            for _ in range(self.n_estimators):
                residuals = [yi - fi for yi, fi in zip(y_flt, scores)]
                tree = SmallDecisionTree(
                    task="regression",
                    max_depth=self.max_depth,
                    min_samples_split=max(2, 2 * self.min_samples_leaf),
                    min_samples_leaf=self.min_samples_leaf,
                ).fit(xs, residuals)
                for i in range(n):
                    scores[i] += self.learning_rate * tree._traverse(xs[i]).value
                self.trees_.append(tree)

        self.is_fitted_ = True
        return self

    def _raw_scores(self, x: Sequence[Sequence[float]]) -> list[float]:
        if not self.is_fitted_:
            raise OrderBaselineValidationError("BoostedStumpsEnsemble called before fit")
        xs = _validate_x_matrix(x)
        out = [self.base_score_] * len(xs)
        lr = self.learning_rate
        for tree in self.trees_:
            for i, row in enumerate(xs):
                out[i] += lr * tree._traverse(row).value
        return out

    def predict_proba(self, x: Sequence[Sequence[float]]) -> list[list[float]]:
        if self.task != "binary":
            raise OrderBaselineValidationError("predict_proba is only defined for binary BoostedStumpsEnsemble")
        return [[1.0 - _sigmoid(f), _sigmoid(f)] for f in self._raw_scores(x)]

    def predict(self, x: Sequence[Sequence[float]]) -> list[Any]:
        scores = self._raw_scores(x)
        if self.task == "binary":
            c0, c1 = self.classes_[0], self.classes_[1]
            return [c1 if f >= 0.0 else c0 for f in scores]
        return scores

    def score(self, x: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        preds = self.predict(x)
        return sum(1 for a, b in zip(preds, y) if a == b) / float(len(y))

    def mae(self, x: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        preds = self.predict(x)
        return math.fsum(abs(float(p) - float(t)) for p, t in zip(preds, y)) / float(len(y))


# ---------------------------------------------------------------------------
# Simple Interpretable Model 5: Sparse <=6-Pattern Rule Selector (for O4)
# ---------------------------------------------------------------------------
def _deterministic_k_folds(y: Sequence[Any], n_folds: int, *, stratified: bool, seed: int) -> list[list[int]]:
    n = len(y)
    k = max(2, min(int(n_folds), n))
    rng = random.Random(int(seed))
    folds: list[list[int]] = [[] for _ in range(k)]
    if stratified:
        by_cls: dict[Any, list[int]] = {}
        for i, label in enumerate(y):
            by_cls.setdefault(label, []).append(i)
        cursor = 0
        for cls in sorted(by_cls.keys()):
            idxs = by_cls[cls]
            rng.shuffle(idxs)
            for idx in idxs:
                folds[cursor % k].append(idx)
                cursor += 1
    else:
        idxs = list(range(n))
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs):
            folds[pos % k].append(idx)
    return [f for f in folds if f]


class SparsePatternRuleSelector:
    """Forward-stepwise <=6-pattern rule selector over 3/4-event poset patterns (for O4).

    All feature selection and cross-validation run strictly inside the training split.
    """

    def __init__(
        self,
        *,
        task: str = "binary",
        max_patterns: int = MAX_SPARSE_PATTERNS,
        l2: float = 1e-2,
        cv_folds: int = 5,
        min_gain: float = 1e-5,
        seed: int = 0,
    ) -> None:
        if task not in ("binary", "multiclass", "regression"):
            raise OrderBaselineValidationError(f"Unknown task {task!r}; expected binary|multiclass|regression")
        if max_patterns < 1 or max_patterns > MAX_SPARSE_PATTERNS:
            raise OrderBaselineValidationError(
                f"SparsePatternRuleSelector max_patterns must lie in [1, {MAX_SPARSE_PATTERNS}], got {max_patterns}"
            )
        self.task = task
        self.max_patterns = int(max_patterns)
        self.l2 = float(l2)
        self.cv_folds = int(cv_folds)
        self.min_gain = float(min_gain)
        self.seed = int(seed)
        self.candidate_names_: list[str] = []
        self.selected_indices_: list[int] = []
        self.selected_names_: list[str] = []
        self.selection_path_: list[dict[str, Any]] = []
        self.model_: LogisticRegressionL2 | RidgeRegressionL2 | None = None
        self.is_fitted_: bool = False

    def _subset_matrix(self, xs: list[list[float]], cols: Sequence[int]) -> list[list[float]]:
        return [[row[c] for c in cols] for row in xs]

    def _cv_loss(self, xs: list[list[float]], y: Sequence[Any], cols: Sequence[int], folds: list[list[int]]) -> float:
        sub = self._subset_matrix(xs, cols)
        losses: list[float] = []
        for val_idx in folds:
            val_set = set(val_idx)
            tr_x = [sub[i] for i in range(len(sub)) if i not in val_set]
            tr_y = [y[i] for i in range(len(sub)) if i not in val_set]
            va_x = [sub[i] for i in val_idx]
            va_y = [y[i] for i in val_idx]
            if self.task in ("binary", "multiclass"):
                if len(set(tr_y)) < 2:
                    continue
                m = LogisticRegressionL2(l2=self.l2, max_iter=60)
                m.fit(tr_x, tr_y)
                losses.append(m.log_loss(va_x, va_y))
            else:
                m_r = RidgeRegressionL2(l2=self.l2)
                m_r.fit(tr_x, tr_y)
                losses.append(m_r.mae(va_x, [float(v) for v in va_y]))
        if not losses:
            raise OrderBaselineValidationError("Could not form any valid CV fold during pattern selection")
        return math.fsum(losses) / float(len(losses))

    def fit(
        self,
        x_patterns_train: Sequence[Sequence[float]],
        y_train: Sequence[Any],
        *,
        pattern_names: Sequence[str] | None = None,
    ) -> SparsePatternRuleSelector:
        xs = _validate_x_matrix(x_patterns_train)
        n = len(xs)
        p = len(xs[0])
        if len(y_train) != n:
            raise OrderBaselineValidationError(f"Length mismatch: len(X)={n} vs len(y)={len(y_train)}")
        if pattern_names is None:
            self.candidate_names_ = (
                list(PATTERN_FEATURE_NAMES) if p == len(PATTERN_FEATURE_NAMES) else [f"pat_{j}" for j in range(p)]
            )
        else:
            if len(pattern_names) != p:
                raise OrderBaselineValidationError(f"Expected {p} pattern names, got {len(pattern_names)}")
            self.candidate_names_ = [str(nm) for nm in pattern_names]

        stratified = self.task in ("binary", "multiclass")
        folds = _deterministic_k_folds(y_train, self.cv_folds, stratified=stratified, seed=self.seed)

        selected: list[int] = []
        remaining = list(range(p))
        best_prev_loss = float("inf")
        path: list[dict[str, Any]] = []
        limit = min(self.max_patterns, p)

        for step in range(1, limit + 1):
            best_cand = -1
            best_loss = float("inf")
            for cand in remaining:
                trial_cols = selected + [cand]
                loss = self._cv_loss(xs, y_train, trial_cols, folds)
                if loss < best_loss - 1e-12:
                    best_loss = loss
                    best_cand = cand
            if best_cand < 0:
                break
            improvement = best_prev_loss - best_loss if math.isfinite(best_prev_loss) else float("inf")
            if step > 1 and improvement < self.min_gain:
                break
            selected.append(best_cand)
            remaining.remove(best_cand)
            best_prev_loss = best_loss
            path.append(
                {
                    "step": step,
                    "added_pattern": self.candidate_names_[best_cand],
                    "selected_patterns": [self.candidate_names_[c] for c in selected],
                    "cv_loss": float(best_loss),
                }
            )

        self.selected_indices_ = selected
        self.selected_names_ = [self.candidate_names_[c] for c in selected]
        self.selection_path_ = path
        sub_tr = self._subset_matrix(xs, selected)
        if self.task in ("binary", "multiclass"):
            self.model_ = LogisticRegressionL2(l2=self.l2).fit(sub_tr, y_train)
        else:
            self.model_ = RidgeRegressionL2(l2=self.l2).fit(sub_tr, [float(v) for v in y_train])
        self.is_fitted_ = True
        return self

    def predict(self, x_patterns: Sequence[Sequence[float]]) -> list[Any]:
        if not self.is_fitted_ or self.model_ is None:
            raise OrderBaselineValidationError("SparsePatternRuleSelector.predict called before fit")
        xs = _validate_x_matrix(x_patterns)
        return self.model_.predict(self._subset_matrix(xs, self.selected_indices_))

    def predict_proba(self, x_patterns: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.is_fitted_ or not isinstance(self.model_, LogisticRegressionL2):
            raise OrderBaselineValidationError("predict_proba requires a fitted classification selector")
        xs = _validate_x_matrix(x_patterns)
        return self.model_.predict_proba(self._subset_matrix(xs, self.selected_indices_))

    def export_sparse_rule(self) -> dict[str, Any]:
        if not self.is_fitted_ or self.model_ is None:
            raise OrderBaselineValidationError("Selector is not fitted")
        return {
            "model": "SparsePatternRuleSelector",
            "task": self.task,
            "n_selected": len(self.selected_names_),
            "max_patterns": self.max_patterns,
            "selected_patterns": list(self.selected_names_),
            "selection_path": list(self.selection_path_),
            "linear_rule": self.model_.export_linear_rule(self.selected_names_),
        }


# ---------------------------------------------------------------------------
# Exact Statistical CIs, Mandatory Controls & O1-O5 Evaluators
# ---------------------------------------------------------------------------
def wilson_ci95(k: int, n: int, z: float = WILSON_Z95) -> tuple[float, float]:
    """Exact two-sided Wilson score 95% confidence interval for binomial proportion `k / n`."""
    if n <= 0 or k < 0 or k > n:
        raise OrderBaselineValidationError(f"Invalid binomial counts k={k}, n={n}")
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_binomial_two_sided_p(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial p-value in pure stdlib using `math.lgamma`."""
    if n <= 0 or k < 0 or k > n or not (0.0 < p0 < 1.0):
        raise OrderBaselineValidationError(f"Invalid binomial test parameters k={k}, n={n}, p0={p0}")
    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    lg_n1 = math.lgamma(n + 1)

    def pmf(x: int) -> float:
        return math.exp(lg_n1 - math.lgamma(x + 1) - math.lgamma(n - x + 1) + x * log_p + (n - x) * log_q)

    pk = pmf(k)
    tol = pk * (1.0 + 1e-12)
    pval = math.fsum(px for x in range(n + 1) if (px := pmf(x)) <= tol)
    return min(1.0, max(0.0, pval))


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    m = len(sorted_vals)
    if m == 0:
        return float("nan")
    if m == 1:
        return float(sorted_vals[0])
    pos = q * float(m - 1)
    lo = int(math.floor(pos))
    hi = min(m - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def student_t_two_sided_cdf(t_abs: float, df: int) -> float:
    """Exact pure-stdlib two-sided Student-t CDF `P(|T_df| <= t_abs)` for integer `df >= 1`."""
    if df < 1:
        raise OrderBaselineValidationError(f"Student-t df must be >= 1, got {df}")
    if not math.isfinite(t_abs):
        return 1.0 if t_abs > 0.0 else 0.0
    if t_abs <= 0.0:
        return 0.0
    s = t_abs / math.hypot(math.sqrt(float(df)), t_abs)
    c2 = float(df) / (float(df) + t_abs * t_abs)
    if df % 2 == 1:
        m = (df - 1) // 2
        theta = math.atan2(t_abs, math.sqrt(float(df)))
        if m == 0:
            return min(1.0, max(0.0, (2.0 / math.pi) * theta))
        term = 1.0
        acc = 1.0
        for k in range(1, m):
            term *= (2.0 * float(k)) / (2.0 * float(k) + 1.0) * c2
            acc += term
        return min(1.0, max(0.0, (2.0 / math.pi) * (theta + s * math.sqrt(c2) * acc)))
    m = df // 2
    term = 1.0
    acc = 1.0
    for k in range(1, m):
        term *= (2.0 * float(k) - 1.0) / (2.0 * float(k)) * c2
        acc += term
    return min(1.0, max(0.0, s * acc))


def student_t_crit95(df: int, *, alpha: float = 0.05) -> float:
    """Exact pure-stdlib two-sided Student-t critical quantile `t_{1 - alpha/2, df}` via bisection."""
    if df < 1:
        raise OrderBaselineValidationError(f"Student-t df must be >= 1, got {df}")
    if not (0.0 < alpha < 1.0):
        raise OrderBaselineValidationError(f"alpha must lie in (0, 1), got {alpha}")
    target = 1.0 - alpha
    lo, hi = 0.0, 20.0
    while student_t_two_sided_cdf(hi, df) < target:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def assert_shuffled_label_control_passes(
    control_report: Mapping[str, Any],
    *,
    chance_level: float = 0.5,
) -> dict[str, Any]:
    """Fail-closed guard verifying the honest shuffled-label 95% CI covers `chance_level`.

    Prefers `chance_ci95` (between-shuffle Student-t 95% CI for `n_shuffles >= 2`, or exact
    single-shuffle Wilson 95% CI for `n_shuffles == 1`), with fallback to `student_t_ci95`
    or `wilson_ci95` for manually constructed control reports.
    """
    if "accuracy" not in control_report:
        raise OrderBaselineValidationError("Shuffled-label control report missing required accuracy field")
    ci = control_report.get("chance_ci95")
    ci_source = "chance_ci95"
    if ci is None:
        if control_report.get("student_t_ci95") is not None:
            ci = control_report["student_t_ci95"]
            ci_source = "student_t_ci95"
        elif control_report.get("wilson_ci95") is not None:
            ci = control_report["wilson_ci95"]
            ci_source = "wilson_ci95"
        else:
            raise OrderBaselineValidationError("Shuffled-label control report missing required CI fields")
    lo, hi = ci
    lo_f, hi_f = float(lo), float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        raise OrderBaselineValidationError(f"Non-finite CI ({ci_source}) in shuffled-label control report")
    if lo_f > chance_level or hi_f < chance_level:
        raise OrderBaselineValidationError(
            f"Shuffled-label control FAILED: acc={float(control_report['accuracy']):.4f}, "
            f"95% CI ({ci_source})=[{lo_f:.4f}, {hi_f:.4f}] does not cover chance={chance_level:.4f}"
        )
    return {
        "passed": True,
        "chance_level": float(chance_level),
        "accuracy": float(control_report["accuracy"]),
        "ci_source": ci_source,
        "chance_ci95": [lo_f, hi_f],
    }


def run_shuffled_label_control(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[Any],
    x_test: Sequence[Sequence[float]],
    y_test: Sequence[Any],
    model_factory: Callable[[], Any],
    *,
    rng: Any | None = None,
    seed: int = 0,
    n_shuffles: int = 5,
    chance_level: float | None = None,
    n_boot: int = 1000,
    strict: bool = False,
) -> dict[str, Any]:
    """Mandatory control: train on randomly permuted `y_train` and verify held-out accuracy is at chance.

    When `n_shuffles >= 2` replicates share the same `x_test`, predictions across shuffles are
    correlated; pooling into a single binomial Wilson CI underestimates the true SE. This
    control therefore computes BOTH:
      - per-shuffle exact Wilson 95% CIs (`per_shuffle_wilson_ci95`), AND
      - the between-shuffle Student-t 95% CI (`student_t_ci95`, `df = n_shuffles - 1`) with
        conservative SE floor `max(se_between, sqrt(p*(1-p)/(R*n_test)))` as the primary
        `chance_ci95` gate (and exact single-shuffle Wilson 95% CI when `n_shuffles == 1`).
    """
    if n_shuffles < 1:
        raise OrderBaselineValidationError(f"n_shuffles must be >= 1, got {n_shuffles}")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test) or not y_train or not y_test:
        raise OrderBaselineValidationError("Invalid train/test sizes for shuffled-label control")
    py_rng = _normalize_rng(rng if rng is not None else seed)
    classes = sorted(set(y_train) | set(y_test))
    expected_chance = float(chance_level) if chance_level is not None else (1.0 / float(len(classes)))

    per_shuffle_accs: list[float] = []
    per_shuffle_wilson: list[list[float]] = []
    per_shuffle_covers: list[bool] = []
    all_hits: list[int] = []
    total_correct = 0
    total_eval = 0

    y_tr_base = list(y_train)
    y_te_list = list(y_test)
    for _ in range(n_shuffles):
        y_shuf = y_tr_base[:]
        py_rng.shuffle(y_shuf)
        model = model_factory()
        model.fit(x_train, y_shuf)
        preds = model.predict(x_test)
        hits = [1 if p == t else 0 for p, t in zip(preds, y_te_list)]
        k_c = sum(hits)
        n_e = len(hits)
        per_shuffle_accs.append(float(k_c) / float(n_e))
        sw_lo, sw_hi = wilson_ci95(k_c, n_e)
        per_shuffle_wilson.append([float(sw_lo), float(sw_hi)])
        per_shuffle_covers.append(bool(sw_lo <= expected_chance <= sw_hi))
        all_hits.extend(hits)
        total_correct += k_c
        total_eval += n_e

    acc = math.fsum(per_shuffle_accs) / float(n_shuffles)
    pw_lo, pw_hi = wilson_ci95(total_correct, total_eval)

    if n_shuffles >= 2:
        df = n_shuffles - 1
        var_between = math.fsum((a - acc) ** 2 for a in per_shuffle_accs) / float(df)
        sd_between = math.sqrt(max(0.0, var_between))
        se_between = sd_between / math.sqrt(float(n_shuffles))
        t_crit = student_t_crit95(df)
        t_lo = max(0.0, acc - t_crit * se_between)
        t_hi = min(1.0, acc + t_crit * se_between)
        student_t_ci: list[float] | None = [float(t_lo), float(t_hi)]
        se_binom_floor = math.sqrt(max(0.0, acc * (1.0 - acc)) / float(total_eval))
        se_eff = max(se_between, se_binom_floor)
        c_lo = max(0.0, acc - t_crit * se_eff)
        c_hi = min(1.0, acc + t_crit * se_eff)
        if se_eff > 0.0:
            t_stat: float | None = (acc - expected_chance) / se_eff
            t_pval: float | None = max(0.0, min(1.0, 1.0 - student_t_two_sided_cdf(abs(t_stat), df)))
        else:
            t_stat = 0.0 if abs(acc - expected_chance) <= 1e-15 else math.copysign(float("inf"), acc - expected_chance)
            t_pval = 1.0 if abs(acc - expected_chance) <= 1e-15 else 0.0
        ci_method = "student_t_between_shuffles"
        # Cluster bootstrap over shuffle-level replicate accuracies (preserves shared-x_test correlation)
        boot_accs: list[float] = []
        for _ in range(max(100, int(n_boot))):
            s_acc = math.fsum(per_shuffle_accs[py_rng.randrange(n_shuffles)] for _ in range(n_shuffles))
            boot_accs.append(s_acc / float(n_shuffles))
    else:
        df = 0
        sd_between = 0.0
        se_between = 0.0
        t_crit = WILSON_Z95
        student_t_ci = None
        t_stat = None
        t_pval = None
        c_lo, c_hi = pw_lo, pw_hi
        ci_method = "wilson_single_shuffle"
        boot_accs = []
        m_hits = len(all_hits)
        for _ in range(max(100, int(n_boot))):
            s = sum(all_hits[py_rng.randrange(m_hits)] for _ in range(m_hits))
            boot_accs.append(float(s) / float(m_hits))

    boot_accs.sort()
    b_lo = _percentile(boot_accs, 0.025)
    b_hi = _percentile(boot_accs, 0.975)
    covers_chance = c_lo <= expected_chance <= c_hi
    covers_student_t = (student_t_ci[0] <= expected_chance <= student_t_ci[1]) if student_t_ci is not None else covers_chance
    covers_boot = b_lo <= expected_chance <= b_hi

    report = {
        "control": "shuffled_label",
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "ci95_method": ci_method,
        "n_shuffles": int(n_shuffles),
        "n_test_per_shuffle": len(y_te_list),
        "n_correct": int(total_correct),
        "n_total": int(total_eval),
        "chance_level": float(expected_chance),
        "accuracy": float(acc),
        "per_shuffle_accuracies": per_shuffle_accs,
        "per_shuffle_wilson_ci95": per_shuffle_wilson,
        "per_shuffle_covers_chance": per_shuffle_covers,
        "between_shuffle_sd": float(sd_between),
        "between_shuffle_se": float(se_between),
        "student_t_df": int(df),
        "student_t_crit95": float(t_crit),
        "student_t_stat": float(t_stat) if t_stat is not None else None,
        "student_t_p_value": float(t_pval) if t_pval is not None else None,
        "student_t_ci95": student_t_ci,
        "chance_ci95": [float(c_lo), float(c_hi)],
        "pooled_wilson_ci95": [float(pw_lo), float(pw_hi)],
        "wilson_ci95": [float(pw_lo), float(pw_hi)] if n_shuffles == 1 else per_shuffle_wilson[0],
        "bootstrap_ci95": [float(b_lo), float(b_hi)],
        "covers_chance": bool(covers_chance),
        "covers_chance_student_t": bool(covers_student_t),
        "covers_chance_wilson": bool(covers_chance),
        "covers_chance_bootstrap": bool(covers_boot),
        "passed": bool(covers_chance),
    }
    if strict:
        assert_shuffled_label_control_passes(report, chance_level=expected_chance)
    return report


def run_trivial_feature_control(
    train_records: Sequence[Mapping[str, Any]],
    y_train: Sequence[Any],
    test_records: Sequence[Mapping[str, Any]],
    y_test: Sequence[Any],
    *,
    task: str = "binary",
    model_kind: str = "logistic",
    l2: float = 1e-2,
    max_depth: int = 3,
) -> dict[str, Any]:
    """Mandatory control: fit & evaluate simple model seeing ONLY `(n_elements, pair_fraction, links_per_event)`."""
    assert_trivial_features_only(TRIVIAL_FEATURE_NAMES)
    x_tr = select_feature_matrix(train_records, feature_names=TRIVIAL_FEATURE_NAMES)
    x_te = select_feature_matrix(test_records, feature_names=TRIVIAL_FEATURE_NAMES)

    if task in ("binary", "multiclass"):
        if model_kind == "logistic":
            model: Any = LogisticRegressionL2(l2=l2).fit(x_tr, y_train)
        elif model_kind == "tree":
            model = SmallDecisionTree(task="classification", max_depth=max_depth).fit(x_tr, y_train)
        elif model_kind == "boosted" and task == "binary":
            model = BoostedStumpsEnsemble(task="binary").fit(x_tr, y_train)
        else:
            raise OrderBaselineValidationError(f"Unsupported trivial control model_kind={model_kind!r} for task={task!r}")
        preds = model.predict(x_te)
        n_correct = sum(1 for p, t in zip(preds, y_test) if p == t)
        n_total = len(y_test)
        acc = float(n_correct) / float(n_total)
        w_lo, w_hi = wilson_ci95(n_correct, n_total)
        return {
            "control": "trivial_features_only",
            "kernel_authority": KERNEL_AUTHORITY,
            "epistemic_label": EPISTEMIC_LABEL,
            "task": task,
            "model_kind": model_kind,
            "feature_names": list(TRIVIAL_FEATURE_NAMES),
            "n_correct": int(n_correct),
            "n_total": int(n_total),
            "accuracy": float(acc),
            "error_rate": float(1.0 - acc),
            "wilson_ci95": [float(w_lo), float(w_hi)],
            "predictions": preds,
        }

    if task == "regression":
        if model_kind in ("ridge", "logistic"):
            model = RidgeRegressionL2(l2=l2).fit(x_tr, [float(v) for v in y_train])
        elif model_kind == "tree":
            model = SmallDecisionTree(task="regression", max_depth=max_depth).fit(x_tr, [float(v) for v in y_train])
        elif model_kind == "boosted":
            model = BoostedStumpsEnsemble(task="regression").fit(x_tr, [float(v) for v in y_train])
        else:
            raise OrderBaselineValidationError(f"Unsupported regression model_kind={model_kind!r}")
        preds_f = [float(p) for p in model.predict(x_te)]
        y_te_f = [float(t) for t in y_test]
        mae = math.fsum(abs(p - t) for p, t in zip(preds_f, y_te_f)) / float(len(y_te_f))
        return {
            "control": "trivial_features_only",
            "kernel_authority": KERNEL_AUTHORITY,
            "epistemic_label": EPISTEMIC_LABEL,
            "task": "regression",
            "model_kind": model_kind,
            "feature_names": list(TRIVIAL_FEATURE_NAMES),
            "n_total": len(y_te_f),
            "mae": float(mae),
            "predictions": preds_f,
        }
    raise OrderBaselineValidationError(f"Unknown task {task!r}")


# ---------------------------------------------------------------------------
# Objective Evaluators: O1, O2, O3, O4, O5
# ---------------------------------------------------------------------------
def evaluate_o1_two_level_bootstrap(
    family_errors: Mapping[str, Sequence[tuple[float, float]]],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    ratio_threshold: float = O1_ERROR_RATIO_THRESHOLD,
    aggregation: str = "macro",
) -> dict[str, Any]:
    """O1 evaluator: two-level bootstrap over families (level 1) and orders within family (level 2).

    `family_errors` maps `family_name -> [(network_err_i, best_simple_err_i), ...]`.
    """
    if not family_errors:
        raise OrderBaselineValidationError("family_errors must contain at least one family")
    if aggregation not in ("macro", "micro"):
        raise OrderBaselineValidationError(f"Unknown aggregation {aggregation!r}; expected macro|micro")

    fams = sorted(family_errors.keys())
    fam_data: list[list[tuple[float, float]]] = []
    for f in fams:
        pairs = [(float(a), float(b)) for a, b in family_errors[f]]
        if not pairs:
            raise OrderBaselineValidationError(f"Family {f!r} has zero order records")
        fam_data.append(pairs)

    def _agg(sampled_fams: Sequence[Sequence[tuple[float, float]]]) -> tuple[float, float]:
        if aggregation == "macro":
            net_m = math.fsum(math.fsum(a for a, _ in fp) / float(len(fp)) for fp in sampled_fams) / float(len(sampled_fams))
            sim_m = math.fsum(math.fsum(b for _, b in fp) / float(len(fp)) for fp in sampled_fams) / float(len(sampled_fams))
            return net_m, sim_m
        total_n = sum(len(fp) for fp in sampled_fams)
        net_m = math.fsum(a for fp in sampled_fams for a, _ in fp) / float(total_n)
        sim_m = math.fsum(b for fp in sampled_fams for _, b in fp) / float(total_n)
        return net_m, sim_m

    net_pt, sim_pt = _agg(fam_data)
    ratio_pt = (net_pt / sim_pt) if sim_pt > 0.0 else (0.0 if net_pt == 0.0 else float("inf"))
    diff_pt = sim_pt - net_pt

    rng = random.Random(int(seed))
    n_f = len(fam_data)
    boot_net: list[float] = []
    boot_sim: list[float] = []
    boot_ratio: list[float] = []
    boot_diff: list[float] = []

    for _ in range(max(100, int(n_boot))):
        sampled: list[list[tuple[float, float]]] = []
        for _ in range(n_f):
            fp = fam_data[rng.randrange(n_f)]
            m = len(fp)
            sampled.append([fp[rng.randrange(m)] for _ in range(m)])
        bn, bs = _agg(sampled)
        boot_net.append(bn)
        boot_sim.append(bs)
        boot_diff.append(bs - bn)
        if bs > 0.0:
            boot_ratio.append(bn / bs)
        else:
            boot_ratio.append(0.0 if bn == 0.0 else float("inf"))

    boot_net.sort()
    boot_sim.sort()
    boot_ratio.sort()
    boot_diff.sort()
    r_lo, r_hi = _percentile(boot_ratio, 0.025), _percentile(boot_ratio, 0.975)

    return {
        "objective": "O1",
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "aggregation": aggregation,
        "n_families": n_f,
        "n_orders_total": sum(len(fp) for fp in fam_data),
        "n_boot": max(100, int(n_boot)),
        "ratio_threshold": float(ratio_threshold),
        "network_error": float(net_pt),
        "network_error_ci95": [_percentile(boot_net, 0.025), _percentile(boot_net, 0.975)],
        "best_simple_error": float(sim_pt),
        "best_simple_error_ci95": [_percentile(boot_sim, 0.025), _percentile(boot_sim, 0.975)],
        "error_ratio": float(ratio_pt),
        "error_ratio_ci95": [float(r_lo), float(r_hi)],
        "error_reduction": float(diff_pt),
        "error_reduction_ci95": [_percentile(boot_diff, 0.025), _percentile(boot_diff, 0.975)],
        "passes_o1_point": bool(ratio_pt <= ratio_threshold),
        "passes_o1_ci_upper": bool(r_hi <= ratio_threshold),
    }


def evaluate_o2_map4b_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    target_accuracy: float = O2_DEFAULT_TARGET_ACC,
) -> dict[str, Any]:
    """O2 evaluator: exact MAP-4b binary discriminability accuracy & exact Wilson 95% CI."""
    if len(y_true) != len(y_pred) or not y_true:
        raise OrderBaselineValidationError("y_true and y_pred must be non-empty and equal length")
    yt = [int(v) for v in y_true]
    yp = [int(v) for v in y_pred]
    if any(v not in (0, 1) for v in yt) or any(v not in (0, 1) for v in yp):
        raise OrderBaselineValidationError("O2 MAP-4b evaluation expects binary 0/1 labels")
    n = len(yt)
    correct = sum(1 for a, b in zip(yt, yp) if a == b)
    acc = float(correct) / float(n)
    w_lo, w_hi = wilson_ci95(correct, n)

    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
    n_pos = sum(yt)
    n_neg = n - n_pos
    tpr = float(tp) / float(n_pos) if n_pos > 0 else 0.0
    tnr = float(tn) / float(n_neg) if n_neg > 0 else 0.0

    return {
        "objective": "O2",
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "n_correct": int(correct),
        "n_total": int(n),
        "accuracy": float(acc),
        "wilson_ci95": [float(w_lo), float(w_hi)],
        "tpr": float(tpr),
        "tnr": float(tnr),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "target_accuracy": float(target_accuracy),
        "passes_o2_point": bool(acc >= target_accuracy),
        "passes_o2_wilson_lb": bool(w_lo >= target_accuracy),
    }


def evaluate_o3_dimension_mae(
    true_dims: Sequence[float],
    pred_dims: Sequence[float],
    mm_dims: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    ratio_threshold: float = O3_MAE_RATIO_THRESHOLD,
) -> dict[str, Any]:
    """O3 evaluator: exact dimension MAE, ratio to Myrheim-Meyer, and paired bootstrap 95% CIs."""
    n = len(true_dims)
    if n == 0 or len(pred_dims) != n or len(mm_dims) != n:
        raise OrderBaselineValidationError("true_dims, pred_dims, and mm_dims must be non-empty equal-length sequences")
    e_model = [abs(float(p) - float(t)) for p, t in zip(pred_dims, true_dims)]
    e_mm = [abs(float(m) - float(t)) for m, t in zip(mm_dims, true_dims)]
    mae_model = math.fsum(e_model) / float(n)
    mae_mm = math.fsum(e_mm) / float(n)
    ratio_pt = (mae_model / mae_mm) if mae_mm > 0.0 else (0.0 if mae_model == 0.0 else float("inf"))

    rng = random.Random(int(seed))
    boot_m: list[float] = []
    boot_mm: list[float] = []
    boot_r: list[float] = []
    for _ in range(max(100, int(n_boot))):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = math.fsum(e_model[i] for i in idxs) / float(n)
        bmm = math.fsum(e_mm[i] for i in idxs) / float(n)
        boot_m.append(bm)
        boot_mm.append(bmm)
        boot_r.append((bm / bmm) if bmm > 0.0 else (0.0 if bm == 0.0 else float("inf")))

    boot_m.sort()
    boot_mm.sort()
    boot_r.sort()
    r_lo, r_hi = _percentile(boot_r, 0.025), _percentile(boot_r, 0.975)

    return {
        "objective": "O3",
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "n_orders": int(n),
        "n_boot": max(100, int(n_boot)),
        "ratio_threshold": float(ratio_threshold),
        "model_mae": float(mae_model),
        "model_mae_ci95": [_percentile(boot_m, 0.025), _percentile(boot_m, 0.975)],
        "myrheim_meyer_mae": float(mae_mm),
        "myrheim_meyer_mae_ci95": [_percentile(boot_mm, 0.025), _percentile(boot_mm, 0.975)],
        "mae_ratio": float(ratio_pt),
        "mae_ratio_ci95": [float(r_lo), float(r_hi)],
        "passes_o3_point": bool(ratio_pt <= ratio_threshold),
        "passes_o3_ci_upper": bool(r_hi <= ratio_threshold),
    }


def evaluate_o4_sparse_pattern_retention(
    baseline_errors: Sequence[float],
    sparse_errors: Sequence[float],
    network_errors: Sequence[float],
    selected_patterns: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    min_retention: float = O4_MIN_GAIN_RETENTION,
) -> dict[str, Any]:
    """O4 evaluator: verifies `<= 6` patterns retain `>= 80%` of network error-reduction gain."""
    if len(selected_patterns) == 0 or len(selected_patterns) > MAX_SPARSE_PATTERNS:
        raise OrderBaselineValidationError(
            f"O4 requires 1..{MAX_SPARSE_PATTERNS} selected patterns, got {len(selected_patterns)}"
        )
    n = len(baseline_errors)
    if n == 0 or len(sparse_errors) != n or len(network_errors) != n:
        raise OrderBaselineValidationError("Error arrays must be non-empty and equal length")
    eb = [float(v) for v in baseline_errors]
    es = [float(v) for v in sparse_errors]
    en = [float(v) for v in network_errors]
    mb = math.fsum(eb) / float(n)
    ms = math.fsum(es) / float(n)
    mn = math.fsum(en) / float(n)
    net_gain = mb - mn
    sparse_gain = mb - ms
    ret_pt = (sparse_gain / net_gain) if net_gain > 0.0 else 0.0

    rng = random.Random(int(seed))
    boot_ret: list[float] = []
    for _ in range(max(100, int(n_boot))):
        idxs = [rng.randrange(n) for _ in range(n)]
        gb = math.fsum(eb[i] for i in idxs) / float(n)
        gs = math.fsum(es[i] for i in idxs) / float(n)
        gn = math.fsum(en[i] for i in idxs) / float(n)
        ng = gb - gn
        boot_ret.append(((gb - gs) / ng) if ng > 0.0 else 0.0)
    boot_ret.sort()
    r_lo, r_hi = _percentile(boot_ret, 0.025), _percentile(boot_ret, 0.975)

    return {
        "objective": "O4",
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "n_orders": int(n),
        "n_selected_patterns": len(selected_patterns),
        "selected_patterns": list(selected_patterns),
        "baseline_error": float(mb),
        "sparse_error": float(ms),
        "network_error": float(mn),
        "network_gain": float(net_gain),
        "sparse_gain": float(sparse_gain),
        "retention_ratio": float(ret_pt),
        "retention_ratio_ci95": [float(r_lo), float(r_hi)],
        "min_retention": float(min_retention),
        "passes_o4_point": bool(net_gain > 0.0 and ret_pt >= min_retention),
        "passes_o4_ci_lower": bool(net_gain > 0.0 and r_lo >= min_retention),
    }


def evaluate_o5_chance_check(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    chance_level: float = 0.5,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """O5 evaluator: exact chance check with Wilson 95% CI, bootstrap 95% CI, and exact binomial p-value."""
    if len(y_true) != len(y_pred) or not y_true:
        raise OrderBaselineValidationError("y_true and y_pred must be non-empty and equal length")
    hits = [1 if a == b else 0 for a, b in zip(y_true, y_pred)]
    n = len(hits)
    k = sum(hits)
    acc = float(k) / float(n)
    w_lo, w_hi = wilson_ci95(k, n)
    p_binom = exact_binomial_two_sided_p(k, n, p0=chance_level)

    rng = random.Random(int(seed))
    boot_accs: list[float] = []
    for _ in range(max(100, int(n_boot))):
        s = sum(hits[rng.randrange(n)] for _ in range(n))
        boot_accs.append(float(s) / float(n))
    boot_accs.sort()
    b_lo, b_hi = _percentile(boot_accs, 0.025), _percentile(boot_accs, 0.975)

    return {
        "objective": "O5",
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "n_correct": int(k),
        "n_total": int(n),
        "chance_level": float(chance_level),
        "accuracy": float(acc),
        "wilson_ci95": [float(w_lo), float(w_hi)],
        "bootstrap_ci95": [float(b_lo), float(b_hi)],
        "exact_binomial_p": float(p_binom),
        "at_chance_wilson": bool(w_lo <= chance_level <= w_hi),
        "at_chance_bootstrap": bool(b_lo <= chance_level <= b_hi),
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Canonical & Random Poset Builders (for Tests & Benchmarks)
# ---------------------------------------------------------------------------
def make_chain_poset(n: int) -> list[list[int]]:
    """Build strict total order C_n (0 < 1 < ... < n-1)."""
    return [[1 if i < j else 0 for j in range(n)] for i in range(n)]


def make_antichain_poset(n: int) -> list[list[int]]:
    """Build strict antichain A_n (no comparable pairs)."""
    return [[0] * n for _ in range(n)]


def make_crown_poset(k: int) -> list[list[int]]:
    """Build standard k-crown poset on 2k vertices: a_i < b_i and a_i < b_{(i+1) mod k}."""
    if k < 2:
        raise OrderBaselineValidationError(f"Crown poset requires k >= 2, got {k}")
    n = 2 * k
    adj = [[0] * n for _ in range(n)]
    for i in range(k):
        adj[i][k + i] = 1
        adj[i][k + ((i + 1) % k)] = 1
    return adj


def make_diamond_poset() -> list[list[int]]:
    """Build 4-element diamond poset B_2 (0 < 1, 0 < 2, 1 < 3, 2 < 3, 0 < 3)."""
    return [
        [0, 1, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
    ]


def make_layered_poset(layer_sizes: Sequence[int], *, edge_prob: float = 0.6, seed: int = 0) -> list[list[int]]:
    """Build a transitively closed layered strict poset with given layer sizes."""
    rng = random.Random(int(seed))
    n = sum(int(s) for s in layer_sizes)
    layer_of: list[int] = []
    for l_idx, sz in enumerate(layer_sizes):
        layer_of.extend([l_idx] * int(sz))
    adj = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if layer_of[i] < layer_of[j] and rng.random() < edge_prob:
                adj[i][j] = 1
    # Floyd-Warshall transitive closure (DAG so strictly acyclic)
    for k in range(n):
        ak = adj[k]
        for i in range(n):
            if adj[i][k]:
                ai = adj[i]
                for j in range(n):
                    if ak[j]:
                        ai[j] = 1
    return adj


def make_random_poset(n: int, *, edge_prob: float = 0.2, seed: int = 0, shuffle: bool = True) -> list[list[int]]:
    """Build a random transitively closed strict poset on `n` vertices (optionally vertex-shuffled)."""
    rng = random.Random(int(seed))
    adj = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < edge_prob:
                adj[i][j] = 1
    for k in range(n):
        ak = adj[k]
        for i in range(k):
            if adj[i][k]:
                ai = adj[i]
                for j in range(k + 1, n):
                    if ak[j]:
                        ai[j] = 1
    if shuffle and n >= 2:
        perm = list(range(n))
        rng.shuffle(perm)
        return permute_poset(adj, perm)
    return adj


def make_minkowski_sprinkling_poset(n: int, *, dim: int = 2, seed: int = 0) -> list[list[int]]:
    """Uniform sprinkling into a `dim`-dimensional flat Minkowski causal diamond (pure stdlib)."""
    if dim < 2:
        raise OrderBaselineValidationError(f"Minkowski dimension must be >= 2, got {dim}")
    rng = random.Random(int(seed))
    if dim == 2:
        pts = [(rng.random(), rng.random()) for _ in range(n)]
        return [
            [1 if (pts[i][0] < pts[j][0] and pts[i][1] < pts[j][1]) else 0 for j in range(n)]
            for i in range(n)
        ]
    # Exact rejection-free uniform sampling in d-dimensional Alexandrov diamond |t| + ||x|| <= 1
    pts_d: list[tuple[float, tuple[float, ...]]] = []
    d_space = dim - 1
    while len(pts_d) < n:
        t = rng.uniform(-1.0, 1.0)
        r_max = 1.0 - abs(t)
        # Accept with probability r_max^{d-1} so density is uniform in d-volume
        if rng.random() > (r_max ** d_space):
            continue
        # Uniform point inside (d-1)-ball of radius r_max
        g = [rng.gauss(0.0, 1.0) for _ in range(d_space)]
        norm = math.sqrt(math.fsum(v * v for v in g))
        if norm <= 1e-15:
            continue
        rad = r_max * (rng.random() ** (1.0 / float(d_space)))
        x = tuple(rad * v / norm for v in g)
        pts_d.append((t, x))
    adj = [[0] * n for _ in range(n)]
    for i in range(n):
        ti, xi = pts_d[i]
        for j in range(n):
            tj, xj = pts_d[j]
            dt = tj - ti
            if dt > 0.0:
                dist2 = math.fsum((a - b) ** 2 for a, b in zip(xi, xj))
                if dt * dt > dist2:
                    adj[i][j] = 1
    return adj
