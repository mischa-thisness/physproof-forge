#!/usr/bin/env python3
"""Round 8 ORDER-1a: Deterministic Causal-Set Training World Generators & Anti-Trap Guards.

Generates on-the-fly finite strict partial orders (causal sets) for Round 8 ORDER training
across sizes ``N in {128, 256, 512, 1024, 2048}`` without writing large datasets to disk:

- **Spacetime families (label = 1)** in dimensions ``d in {2, 3, 4, 5}`` and regions
  ``{double_cone, box, ball, slab}``:
    1. Flat Minkowski (``flat``), including exact equal-volume flat diamond matching to ``dS_d``.
    2. Flat-slice de Sitter (``ds``) with metric ``ds^2 = (H eta)^{-2}(-d eta^2 + dx^2)`` and
       exact volume density ``(-eta)^{-d}`` (matching ``map4b_single_order_discriminability.py``
       at ``d = 4`` for ``H*tau in {0.5, 1.0, 1.5, 2.0}``).
    3. Poincare-patch Anti-de Sitter (``ads``) with metric
       ``ds^2 = (L / z)^2 (-dt^2 + dx_perp^2 + dz^2)`` on compact sub-regions bounded strictly
       away from ``z = 0`` with exact volume density ``z^{-d}``.
- **Non-spacetime training families (label = 0)**:
    1. Generalized Kleitman-Rothschild layered orders (``layered``, ``k in {2, 3, 4, 5}``).
    2. Grown orders via Rideout-Sorkin transitive percolation (``transitive_percolation``).
    3. Perturbed and transitively re-closed sprinklings (``perturbed_sprinkling``).
    4. Regular / lightly jittered causal lattices (``lattice``, ``d in {2, 3, 4, 5}``).
- **Known-Bayes-optimal synthetic verification tasks**:
    1. ``bayes_2layer_density`` (exact closed-form Binomial Bayes error rate).
    2. ``bayes_2layer_hetero`` (matched-``f2`` 2-layer poset with exact permutation-invariant
       per-order log-likelihood ratio).

Clean-room implementation using Python >= 3.10 standard library at module top level
(``pyproject.toml`` ``dependencies = []``); optional ``numpy`` / ``torch`` vectorized fast paths
are lazy-imported strictly inside fast-path functions.

Every numerical output is strictly ``computed, not proved`` (``KERNEL_AUTHORITY == 0``).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import random
import re
from typing import Any, Iterator, Sequence


# ---------------------------------------------------------------------------
# Constants & Epistemic Metadata
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
EPISTEMIC_BANNER: str = "computed, not proved"
EPISTEMIC_CODE: str = "computed_not_proved"
SCHEMA_R8_ORDER_WORLD: str = "physproof-r8-order-world-train/v1"
ORDER_SEED_DOMAIN: str = "R8-ORDER-2027-01-01"

TRAIN_SIZES: tuple[int, ...] = (128, 256, 512, 1024, 2048)
TRAIN_DIMS: tuple[int, ...] = (2, 3, 4, 5)
TRAIN_REGIONS: tuple[str, ...] = ("double_cone", "box", "ball", "slab")
DS_H_TAU_GRID: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
ADS_CHI_GRID: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
LAYERED_K_VALUES: tuple[int, ...] = (2, 3, 4, 5)

SPACETIME_FAMILIES: frozenset[str] = frozenset({"flat", "ds", "ads"})
NON_SPACETIME_TRAIN_FAMILIES: frozenset[str] = frozenset(
    {"layered", "transitive_percolation", "perturbed_sprinkling", "lattice"}
)
ALL_TRAIN_FAMILIES: frozenset[str] = SPACETIME_FAMILIES | NON_SPACETIME_TRAIN_FAMILIES

# Trap 1: Matched comparable-pair fraction tolerances (per-family & pooled)
MAX_MATCHED_F2_TOL_LARGE_N: float = 0.008  # N >= 1024
MAX_MATCHED_F2_TOL_SMALL_N: float = 0.012  # N < 1024
MAX_MATCHED_F2_TOL: float = MAX_MATCHED_F2_TOL_SMALL_N
PAIRED_F2_MIN: float = 0.002
PAIRED_F2_MAX: float = 0.95
MAX_PAIRED_F2_RESAMPLE_RETRIES: int = 64
DEFAULT_SLAB_ASPECT: float = 0.45
SLAB_ASPECT_CHOICES: tuple[float, ...] = (0.35, 0.45, 0.60, 0.75)
PERTURBED_Q_DEL_CHOICES: tuple[float, ...] = (0.10, 0.25, 0.40)
MIN_MATCHED_LATTICE_JITTER: float = 0.02

# Trap 2: Forbidden metadata field names on model inputs
FORBIDDEN_MODEL_INPUT_FIELDS: frozenset[str] = frozenset(
    {
        "coords",
        "coordinates",
        "points",
        "times",
        "time",
        "label",
        "y",
        "family",
        "dim",
        "dimension",
        "curvature",
        "h_tau",
        "chi",
        "region",
        "params",
        "seed",
        "metadata",
        "generator",
        "is_manifold",
        "is_spacetime",
    }
)

# Trap 3: Smooth uneven density in flat space is conformally equivalent to a curved metric
# and MUST NEVER be labeled as a non-spacetime fake (label = 0).
FORBIDDEN_SMOOTH_DENSITY_FAKE_NAMES: frozenset[str] = frozenset(
    {
        "uneven_flat",
        "smooth_density_flat",
        "inhomogeneous_flat",
        "variable_density_flat",
        "conformal_flat",
        "weighted_flat",
        "density_modulated_flat",
        "curved_density_flat",
    }
)
_SMOOTH_DENSITY_FAKE_RE = re.compile(
    r"(?:uneven|smooth[_-]?density|inhomogeneous|variable[_-]?density|conformal|weighted|density[_-]?modulated)"
    r"[_-]*(?:flat|minkowski)",
    re.IGNORECASE,
)


class OrderValidationError(ValueError):
    """Fail-closed validation error for ORDER anti-trap and partial-order guards."""


@dataclass(frozen=True)
class CausalOrderSample:
    """Generator-side causal order holding both the strict poset and hidden metadata.

    Downstream models MUST NEVER read ``CausalOrderSample`` directly; pass through
    ``to_model_input(sample, rng)`` to apply a uniform random vertex permutation and
    strip every coordinate, time, and generator parameter.
    """

    n_elements: int
    future_masks: tuple[int, ...] | None
    adj: Any
    backend: str
    label: int
    family: str
    dim: int | None
    curvature: float | None
    region: str | None
    params: dict[str, Any]
    seed: int
    f2: float
    f3: float
    is_shuffled: bool = False


@dataclass(frozen=True, slots=True)
class ModelInputOrder:
    """Strictly stripped, uniformly vertex-permuted causal order safe for model input.

    Contains ONLY ``n_elements`` and the permuted adjacency matrix ``adj`` (zero
    coordinates, times, labels, dimensions, curvatures, regions, or generator params).
    """

    n_elements: int
    adj: Any


# ---------------------------------------------------------------------------
# Deterministic Seed Derivation & Backend Detection
# ---------------------------------------------------------------------------
def derive_world_seed(
    family: str,
    n_pts: int,
    split: str,
    index: int,
    *,
    dim: int | None = None,
    region: str | None = None,
    extra: str = "",
    domain: str = ORDER_SEED_DOMAIN,
) -> int:
    """Derive a cryptographically disjoint unsigned 64-bit deterministic seed."""
    payload = (
        f"{domain}|{family}|{dim if dim is not None else 'na'}|"
        f"{region if region is not None else 'na'}|{int(n_pts)}|{split}|{int(index)}|{extra}"
    )
    digest = hashlib.sha256(payload.encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _is_numpy_array(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__.split(".")[0] == "numpy" and hasattr(obj, "ndim") and hasattr(obj, "shape")


def _is_torch_tensor(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__.split(".")[0] == "torch" and hasattr(obj, "ndim") and hasattr(obj, "shape")


def _resolve_backend(backend: str) -> str:
    if backend in ("python", "numpy", "torch"):
        return backend
    if backend == "auto":
        try:
            import torch  # noqa: F401
            return "torch"
        except ImportError:
            pass
        try:
            import numpy  # noqa: F401
            return "numpy"
        except ImportError:
            return "python"
    raise OrderValidationError(f"Unsupported backend {backend!r}; expected 'python', 'numpy', 'torch', or 'auto'")


def _resolve_torch_device(device: str | None = None) -> Any:
    import torch

    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Representation Conversions (Bitsets <-> 2D List / NumPy / Torch)
# ---------------------------------------------------------------------------
def bitsets_to_adj_list(future_masks: Sequence[int], n: int | None = None) -> list[list[int]]:
    """Convert row bitsets ``future_masks`` to an ``N x N`` binary list-of-lists."""
    size = len(future_masks) if n is None else int(n)
    if size != len(future_masks):
        raise OrderValidationError(f"Bitset length {len(future_masks)} != n={size}")
    adj = [[0] * size for _ in range(size)]
    for i, mask in enumerate(future_masks):
        rem = int(mask)
        row = adj[i]
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            if j >= size:
                raise OrderValidationError(f"Bitset index {j} out of bounds for n={size}")
            row[j] = 1
            rem ^= lsb
    return adj


def adj_to_bitsets(adj: Any) -> tuple[int, tuple[int, ...]]:
    """Convert any supported adjacency representation into ``(n, tuple_of_int_bitsets)``."""
    if isinstance(adj, CausalOrderSample):
        if adj.future_masks is not None:
            return adj.n_elements, adj.future_masks
        adj = adj.adj
    elif isinstance(adj, ModelInputOrder):
        adj = adj.adj

    if _is_torch_tensor(adj):
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise OrderValidationError(f"Expected square 2D tensor, got shape {tuple(adj.shape)}")
        adj_np = adj.detach().cpu().numpy()
        return adj_to_bitsets(adj_np)

    if _is_numpy_array(adj):
        import numpy as np

        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise OrderValidationError(f"Expected square 2D array, got shape {tuple(adj.shape)}")
        n = int(adj.shape[0])
        if adj.dtype != np.bool_:
            if not np.all((adj == 0) | (adj == 1)):
                raise OrderValidationError("Adjacency array contains non-binary entries")
        b = adj.astype(np.bool_, copy=False)
        masks: list[int] = [0] * n
        rows, cols = np.nonzero(b)
        for r, c in zip(rows.tolist(), cols.tolist()):
            masks[r] |= 1 << c
        return n, tuple(masks)

    if isinstance(adj, (list, tuple)):
        n = len(adj)
        if n == 0:
            return 0, ()
        if isinstance(adj[0], int) and not isinstance(adj[0], bool):
            masks_t = tuple(int(m) for m in adj)
            for m in masks_t:
                if m < 0 or (m >> n) != 0:
                    raise OrderValidationError("Bitset contains negative or out-of-range bits")
            return n, masks_t
        masks = [0] * n
        for i, row in enumerate(adj):
            if not isinstance(row, (list, tuple)) or len(row) != n:
                raise OrderValidationError(f"Adjacency row {i} is not length {n}")
            m = 0
            for j, val in enumerate(row):
                if isinstance(val, bool):
                    iv = int(val)
                elif isinstance(val, int) and val in (0, 1):
                    iv = val
                else:
                    raise OrderValidationError(f"Non-binary adjacency entry at ({i}, {j}): {val!r}")
                if iv:
                    m |= 1 << j
            masks[i] = m
        return n, tuple(masks)

    raise OrderValidationError(f"Unsupported adjacency type: {type(adj).__name__}")


def bitsets_to_numpy(future_masks: Sequence[int]) -> Any:
    """Convert row bitsets to an ``(N, N)`` ``np.uint8`` binary adjacency matrix via ``unpackbits``."""
    import numpy as np

    n = len(future_masks)
    if n == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    n_bytes = (n + 7) // 8
    buf = b"".join(int(m).to_bytes(n_bytes, "little") for m in future_masks)
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n, n_bytes)
    return np.unpackbits(raw, axis=1, bitorder="little")[:, :n].copy()


def _numpy_to_bitsets(b: Any) -> list[int]:
    """Fast pack of a 2D boolean/uint8 ``(N, N)`` NumPy matrix into row bitset ints."""
    import numpy as np

    n = int(b.shape[0])
    if n == 0:
        return []
    packed = np.packbits(b, axis=1, bitorder="little")
    n_bytes = int(packed.shape[1])
    raw = packed.tobytes()
    return [int.from_bytes(raw[i * n_bytes : (i + 1) * n_bytes], "little") for i in range(n)]


def bitsets_to_torch(future_masks: Sequence[int], *, device: str | None = None) -> Any:
    """Convert row bitsets to an ``(N, N)`` ``torch.uint8`` binary adjacency tensor."""
    import torch

    arr = bitsets_to_numpy(future_masks)
    return torch.from_numpy(arr).to(device=_resolve_torch_device(device))


def to_adj_matrix(order: Any, *, backend: str = "python", device: str | None = None) -> Any:
    """Extract a dense ``N x N`` binary adjacency matrix in the requested backend."""
    if isinstance(order, CausalOrderSample):
        if backend == "python":
            if order.future_masks is not None:
                return bitsets_to_adj_list(order.future_masks, order.n_elements)
            _, masks = adj_to_bitsets(order.adj)
            return bitsets_to_adj_list(masks, order.n_elements)
        if backend == "numpy":
            if _is_numpy_array(order.adj):
                import numpy as np
                return order.adj.astype(np.uint8, copy=True)
            if _is_torch_tensor(order.adj):
                import numpy as np
                return order.adj.detach().cpu().numpy().astype(np.uint8, copy=True)
            return bitsets_to_numpy(order.future_masks)
        if backend == "torch":
            import torch
            dev = _resolve_torch_device(device)
            if _is_torch_tensor(order.adj):
                return order.adj.to(device=dev, dtype=torch.uint8).clone()
            if _is_numpy_array(order.adj):
                return torch.from_numpy(order.adj.astype("uint8", copy=False)).to(device=dev)
            return bitsets_to_torch(order.future_masks, device=device)
    if isinstance(order, ModelInputOrder):
        order = order.adj

    if backend == "python":
        _, masks = adj_to_bitsets(order)
        return bitsets_to_adj_list(masks)
    if backend == "numpy":
        import numpy as np
        if _is_numpy_array(order):
            return order.astype(np.uint8, copy=True)
        if _is_torch_tensor(order):
            return order.detach().cpu().numpy().astype(np.uint8, copy=True)
        _, masks = adj_to_bitsets(order)
        return bitsets_to_numpy(masks)
    if backend == "torch":
        import torch
        dev = _resolve_torch_device(device)
        if _is_torch_tensor(order):
            return order.to(device=dev, dtype=torch.uint8).clone()
        if _is_numpy_array(order):
            return torch.from_numpy(order.astype("uint8", copy=False)).to(device=dev)
        _, masks = adj_to_bitsets(order)
        return bitsets_to_torch(masks, device=device)
    raise OrderValidationError(f"Unsupported backend {backend!r}")


# ---------------------------------------------------------------------------
# Trap 5 Guard: Strict Partial Order Verification (Irreflexive, Antisymmetric, Transitive)
# ---------------------------------------------------------------------------
def _assert_bitsets_transitive_fast(masks: Sequence[int]) -> None:
    """Exact transitivity check via bit-skip cover (proved equivalent for irreflexive relations)."""
    n = len(masks)
    for i in range(n):
        mi = int(masks[i])
        rem = mi
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            mj = int(masks[j])
            if (mj & ~mi) != 0:
                raise OrderValidationError(
                    f"Trap 5 violation: poset is not transitive through ({i} -> {j})"
                )
            rem &= ~(lsb | mj)


def assert_valid_strict_poset(adj: Any) -> dict[str, Any]:
    """Fail closed unless ``adj`` is a valid strict partial order.

    Verifies:
      1. Square ``N x N`` binary matrix (entries strictly in ``{0, 1}``).
      2. Irreflexivity: ``diag(adj) == 0``.
      3. Antisymmetry: ``adj & adj^T == 0``.
      4. Transitivity: ``(adj @ adj > 0) <= adj``.
    """
    if isinstance(adj, CausalOrderSample):
        adj = adj.adj if adj.adj is not None else adj.future_masks
    elif isinstance(adj, ModelInputOrder):
        adj = adj.adj

    if _is_torch_tensor(adj):
        import torch

        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise OrderValidationError(f"Poset tensor must be square 2D, got {tuple(adj.shape)}")
        n = int(adj.shape[0])
        if adj.dtype == torch.bool:
            b = adj
        else:
            if not bool(((adj == 0) | (adj == 1)).all().item()):
                raise OrderValidationError("Poset tensor contains non-binary values")
            b = adj != 0
        if bool(torch.diagonal(b).any().item()):
            raise OrderValidationError("Trap 5 violation: poset is not irreflexive (nonzero diagonal)")
        if bool((b & b.T).any().item()):
            raise OrderValidationError("Trap 5 violation: poset is not antisymmetric (2-cycle detected)")
        if n > 0:
            bf = b.to(torch.float32) if n <= 16_000_000 else b.to(torch.int64)
            two_hop = (bf @ bf) > 0.5
            if bool((two_hop & ~b).any().item()):
                raise OrderValidationError("Trap 5 violation: poset is not transitive ((A @ A > 0) <= A failed)")
        c2 = int(b.sum().item())
        return {"valid": True, "n_elements": n, "c2_pairs": c2}

    if _is_numpy_array(adj):
        import numpy as np

        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise OrderValidationError(f"Poset array must be square 2D, got {tuple(adj.shape)}")
        n = int(adj.shape[0])
        if adj.dtype == np.bool_:
            b = adj
        else:
            if not bool(np.all((adj == 0) | (adj == 1))):
                raise OrderValidationError("Poset array contains non-binary values")
            b = adj.astype(np.bool_, copy=False)
        if bool(np.any(np.diagonal(b))):
            raise OrderValidationError("Trap 5 violation: poset is not irreflexive (nonzero diagonal)")
        if bool(np.any(b & b.T)):
            raise OrderValidationError("Trap 5 violation: poset is not antisymmetric (2-cycle detected)")
        if n > 0:
            masks_np = _numpy_to_bitsets(b)
            _assert_bitsets_transitive_fast(masks_np)
        c2 = int(b.sum())
        return {"valid": True, "n_elements": n, "c2_pairs": c2}

    n, masks = adj_to_bitsets(adj)
    for i in range(n):
        if (masks[i] >> i) & 1:
            raise OrderValidationError(f"Trap 5 violation: poset is not irreflexive at vertex {i}")

    for i in range(n):
        mi = masks[i]
        rem = mi
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            rem ^= lsb
            if (masks[j] >> i) & 1:
                raise OrderValidationError(f"Trap 5 violation: poset is not antisymmetric on ({i}, {j})")
            if (masks[j] & ~mi) != 0:
                raise OrderValidationError(
                    f"Trap 5 violation: poset is not transitive through ({i} -> {j})"
                )

    c2 = sum(m.bit_count() for m in masks)
    return {"valid": True, "n_elements": n, "c2_pairs": c2}


# ---------------------------------------------------------------------------
# Pure-Order Invariants, Hasse Reduction & Transitive Closure
# ---------------------------------------------------------------------------
def f2_myrheim_meyer(dim: float) -> float:
    """Exact flat d-dimensional causal diamond ordering fraction ``f2(d)``."""
    if dim <= 0.0:
        raise ValueError(f"Dimension must be positive, got {dim}")
    return math.gamma(dim + 1.0) * math.gamma(0.5 * dim) / (2.0 * math.gamma(1.5 * dim))


def invert_myrheim_meyer_dim(f2: float) -> float:
    """Invert Myrheim-Meyer ``f2(d)`` for ``d in [1, 20]`` via pure-stdlib bisection."""
    if not math.isfinite(f2) or f2 <= 0.0:
        return 20.0
    if f2 >= 1.0:
        return 1.0
    lo, hi = 1.0, 20.0
    for _ in range(72):
        mid = 0.5 * (lo + hi)
        if f2_myrheim_meyer(mid) > f2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def transitive_closure_dag_bitsets(raw_masks: Sequence[int]) -> tuple[int, ...]:
    """Exact transitive closure of a topologically ordered DAG (all edges ``i < j``).

    Uses bit-skip pruning ``rem &= ~(lsb | mj)``: because ``masks[j]`` is already transitively
    closed for all ``j > i``, every vertex ``k in masks[j]`` satisfies ``masks[k] <= masks[j]``
    and need not be revisited.
    """
    n = len(raw_masks)
    masks = [int(m) for m in raw_masks]
    for i in range(n - 1, -1, -1):
        m = masks[i]
        rem = m
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            if j <= i:
                raise OrderValidationError(
                    f"Non-topological edge ({i} -> {j}) passed to DAG transitive closure"
                )
            mj = masks[j]
            m |= mj
            rem &= ~(lsb | mj)
        masks[i] = m
    return tuple(masks)


def _transitive_closure_dag_c2_only(raw_masks: Sequence[int]) -> int:
    """Exact comparable-pair count ``C2`` of the transitive closure of a topological DAG (no unpack)."""
    n = len(raw_masks)
    masks = [int(m) for m in raw_masks]
    c2 = 0
    for i in range(n - 1, -1, -1):
        m = masks[i]
        rem = m
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            mj = masks[j]
            m |= mj
            rem &= ~(lsb | mj)
        masks[i] = m
        c2 += m.bit_count()
    return c2


def transitive_closure_dag_numpy(raw_adj: Any) -> Any:
    """Exact transitive closure of an upper-triangular ``(N, N)`` NumPy DAG."""
    import numpy as np

    n = int(raw_adj.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    b = raw_adj.astype(np.bool_, copy=False)
    raw_masks = _numpy_to_bitsets(b)
    closed = transitive_closure_dag_bitsets(raw_masks)
    return bitsets_to_numpy(closed)


def transitive_closure_dag_torch(raw_adj: Any) -> Any:
    """Exact transitive closure of an upper-triangular ``(N, N)`` PyTorch DAG."""
    import torch

    n = int(raw_adj.shape[0])
    if n == 0:
        return torch.zeros((0, 0), dtype=torch.uint8, device=raw_adj.device)
    b = raw_adj.to(torch.bool)
    if bool(torch.tril(b).any().item()):
        raise OrderValidationError("Non-topological edge passed to PyTorch DAG transitive closure")
    # Repeated squaring converges in at most ceil(log2(height)) <= ceil(log2(n)) steps
    cur = b
    steps = max(1, (n - 1).bit_length())
    for _ in range(steps):
        cur_f = cur.to(torch.float32)
        nxt = cur | ((cur_f @ cur_f) > 0.5)
        if bool(torch.equal(nxt, cur)):
            break
        cur = nxt
    return cur.to(torch.uint8)


def hasse_links_bitsets(future_masks: Sequence[int]) -> tuple[int, ...]:
    """Compute exact Hasse diagram (transitive reduction) bitsets from a strict poset."""
    n = len(future_masks)
    links = [0] * n
    for i in range(n):
        mi = int(future_masks[i])
        two_hop = 0
        rem = mi
        while rem:
            lsb = rem & -rem
            k = lsb.bit_length() - 1
            mk = int(future_masks[k])
            two_hop |= mk
            rem &= ~(lsb | mk)
        links[i] = mi & ~two_hop
    return tuple(links)


def hasse_links(adj: Any) -> Any:
    """Compute exact Hasse diagram (transitive reduction) preserving input backend."""
    if isinstance(adj, CausalOrderSample):
        adj = adj.adj if adj.adj is not None else adj.future_masks
    elif isinstance(adj, ModelInputOrder):
        adj = adj.adj

    if _is_torch_tensor(adj):
        import torch

        b = adj.to(torch.bool)
        bf = b.to(torch.float32)
        two_hop = (bf @ bf) > 0.5
        return (b & ~two_hop).to(torch.uint8)

    if _is_numpy_array(adj):
        import numpy as np

        b = adj.astype(np.bool_, copy=False)
        masks = _numpy_to_bitsets(b)
        return bitsets_to_numpy(hasse_links_bitsets(masks))

    n, masks = adj_to_bitsets(adj)
    link_masks = hasse_links_bitsets(masks)
    return bitsets_to_adj_list(link_masks, n)


def compute_order_invariants(adj: Any) -> dict[str, Any]:
    """Compute exact permutation-invariant order statistics and topological depths."""
    if isinstance(adj, CausalOrderSample):
        if adj.adj is not None:
            adj = adj.adj
        else:
            adj = adj.future_masks
    elif isinstance(adj, ModelInputOrder):
        adj = adj.adj

    if _is_torch_tensor(adj):
        import torch

        b = adj.to(torch.bool)
        n = int(b.shape[0])
        out_deg = b.sum(dim=1).to(torch.int64).cpu().tolist()
        in_deg = b.sum(dim=0).to(torch.int64).cpu().tolist()
        # Topological depth via Kahn's algorithm on bitsets/CPU (or longest-path DP)
        adj_np = b.detach().cpu().numpy()
        topo_depth = _compute_topo_depth_numpy(adj_np)
    elif _is_numpy_array(adj):
        import numpy as np

        b = adj.astype(np.bool_, copy=False)
        n = int(b.shape[0])
        out_deg = b.sum(axis=1, dtype=np.int64).tolist()
        in_deg = b.sum(axis=0, dtype=np.int64).tolist()
        topo_depth = _compute_topo_depth_numpy(b)
    else:
        n, masks = adj_to_bitsets(adj)
        out_deg = [m.bit_count() for m in masks]
        in_deg = [0] * n
        for i, m in enumerate(masks):
            rem = m
            while rem:
                lsb = rem & -rem
                j = lsb.bit_length() - 1
                rem ^= lsb
                in_deg[j] += 1
        topo_depth = _compute_topo_depth_bitsets(masks, in_deg)

    c2 = sum(out_deg)
    c3 = sum(ind * outd for ind, outd in zip(in_deg, out_deg))
    f2 = (2.0 * c2) / float(n * (n - 1)) if n >= 2 else 0.0
    f3 = (6.0 * c3) / float(n * (n - 1) * (n - 2)) if n >= 3 else 0.0
    height = (max(topo_depth) + 1) if n > 0 else 0
    return {
        "n_elements": n,
        "c2_pairs": int(c2),
        "c3_chains": int(c3),
        "f2": float(f2),
        "f3": float(f3),
        "d_mm": invert_myrheim_meyer_dim(f2) if n >= 2 else float("nan"),
        "out_degrees": out_deg,
        "in_degrees": in_deg,
        "topo_depth": topo_depth,
        "height": int(height),
    }


def _compute_topo_depth_bitsets(masks: Sequence[int], in_deg: Sequence[int]) -> list[int]:
    """Longest-chain depth ending at each vertex via Kahn's topological sweep."""
    n = len(masks)
    rem_in = list(in_deg)
    depth = [0] * n
    queue = [i for i in range(n) if rem_in[i] == 0]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        du1 = depth[u] + 1
        rem = masks[u]
        while rem:
            lsb = rem & -rem
            v = lsb.bit_length() - 1
            rem ^= lsb
            if du1 > depth[v]:
                depth[v] = du1
            rem_in[v] -= 1
            if rem_in[v] == 0:
                queue.append(v)
    return depth


def _compute_topo_depth_numpy(b: Any) -> list[int]:
    """Fast vectorized longest-chain depth (peeling minimal elements layer by layer)."""
    import numpy as np

    n = int(b.shape[0])
    if n == 0:
        return []
    in_deg = b.sum(axis=0, dtype=np.int64)
    depth = np.zeros(n, dtype=np.int64)
    alive = np.ones(n, dtype=np.bool_)
    cur_depth = 0
    while True:
        frontier = alive & (in_deg == 0)
        if not bool(np.any(frontier)):
            break
        depth[frontier] = cur_depth
        alive[frontier] = False
        if not bool(np.any(alive)):
            break
        # Decrement in_deg of successors of frontier
        in_deg -= b[frontier].sum(axis=0, dtype=np.int64)
        cur_depth += 1
    return depth.tolist()


# ---------------------------------------------------------------------------
# Trap 2 Guards: Uniform Label Shuffling, Metadata Stripping & Order-Leak Check
# ---------------------------------------------------------------------------
def _make_perm_from_rng(n: int, rng: Any) -> list[int]:
    """Draw a uniform random permutation of ``0..n-1``; fail closed if ``rng is None``."""
    if rng is None:
        raise OrderValidationError(
            "Trap 2 violation: to_model_input requires an explicit rng or integer seed"
        )
    perm = list(range(n))
    if isinstance(rng, random.Random):
        rng.shuffle(perm)
        return perm
    if isinstance(rng, int) and not isinstance(rng, bool):
        random.Random(int(rng)).shuffle(perm)
        return perm
    if hasattr(rng, "permutation"):
        return [int(x) for x in rng.permutation(n).tolist()]
    raise OrderValidationError(f"Unsupported rng type for permutation: {type(rng).__name__}")


def _permute_bitsets(future_masks: Sequence[int], perm: Sequence[int]) -> tuple[int, ...]:
    """Apply vertex relabeling ``old_i -> perm[old_i]`` to row bitsets."""
    n = len(future_masks)
    out = [0] * n
    for old_i, m in enumerate(future_masks):
        new_i = perm[old_i]
        new_m = 0
        rem = int(m)
        while rem:
            lsb = rem & -rem
            old_j = lsb.bit_length() - 1
            rem ^= lsb
            new_m |= 1 << perm[old_j]
        out[new_i] = new_m
    return tuple(out)


def to_model_input(
    order: Any,
    rng: Any,
    *,
    output_backend: str | None = None,
    verify_poset: bool = True,
) -> ModelInputOrder:
    """Apply a uniform random vertex permutation and strip ALL metadata (Trap 2).

    Parameters
    ----------
    order:
        ``CausalOrderSample``, ``ModelInputOrder``, or raw square binary adjacency matrix.
    rng:
        Explicit ``random.Random``, integer seed, or NumPy Generator (required; fails closed if None).
    output_backend:
        Optional ``"python"``, ``"numpy"``, or ``"torch"``; defaults to matching ``order``.
    verify_poset:
        If True (default), runs ``assert_valid_strict_poset`` on the permuted matrix (Trap 5).
    """
    if rng is None:
        raise OrderValidationError(
            "Trap 2 violation: to_model_input requires an explicit rng or integer seed"
        )

    if isinstance(order, CausalOrderSample):
        n = order.n_elements
        target_backend = output_backend or order.backend
        raw_adj = order.adj
        raw_masks = order.future_masks
    elif isinstance(order, ModelInputOrder):
        n = order.n_elements
        raw_adj = order.adj
        raw_masks = None
        if output_backend is not None:
            target_backend = output_backend
        elif _is_torch_tensor(raw_adj):
            target_backend = "torch"
        elif _is_numpy_array(raw_adj):
            target_backend = "numpy"
        else:
            target_backend = "python"
    else:
        raw_adj = order
        raw_masks = None
        if _is_torch_tensor(order):
            n = int(order.shape[0])
            target_backend = output_backend or "torch"
        elif _is_numpy_array(order):
            n = int(order.shape[0])
            target_backend = output_backend or "numpy"
        else:
            n, raw_masks = adj_to_bitsets(order)
            target_backend = output_backend or "python"

    perm = _make_perm_from_rng(n, rng)
    inv_perm = [0] * n
    for old_i, new_i in enumerate(perm):
        inv_perm[new_i] = old_i

    if target_backend == "torch":
        import torch

        if _is_torch_tensor(raw_adj):
            base_t = raw_adj.to(torch.uint8)
        elif _is_numpy_array(raw_adj):
            base_t = torch.from_numpy(raw_adj.astype("uint8", copy=False))
        else:
            masks_t = raw_masks if raw_masks is not None else adj_to_bitsets(raw_adj)[1]
            base_t = bitsets_to_torch(masks_t)
        idx = torch.tensor(inv_perm, dtype=torch.long, device=base_t.device)
        permuted = base_t.index_select(0, idx).index_select(1, idx).contiguous()
    elif target_backend == "numpy":
        import numpy as np

        if _is_numpy_array(raw_adj):
            base_np = raw_adj.astype(np.uint8, copy=False)
        elif _is_torch_tensor(raw_adj):
            base_np = raw_adj.detach().cpu().numpy().astype(np.uint8, copy=False)
        else:
            masks_t = raw_masks if raw_masks is not None else adj_to_bitsets(raw_adj)[1]
            base_np = bitsets_to_numpy(masks_t)
        idx = np.asarray(inv_perm, dtype=np.int64)
        permuted = np.ascontiguousarray(base_np[np.ix_(idx, idx)])
    elif target_backend == "python":
        masks_t = raw_masks if raw_masks is not None else adj_to_bitsets(raw_adj)[1]
        perm_masks = _permute_bitsets(masks_t, perm)
        permuted = bitsets_to_adj_list(perm_masks, n)
    else:
        raise OrderValidationError(f"Unsupported output_backend {target_backend!r}")

    if verify_poset:
        assert_valid_strict_poset(permuted)

    model_input = ModelInputOrder(n_elements=n, adj=permuted)
    assert_model_input_stripped(model_input)
    return model_input


def assert_model_input_stripped(model_input: Any) -> dict[str, Any]:
    """Fail closed if a model input carries any coordinate, time, label, or generator metadata."""
    if isinstance(model_input, dict):
        keys = {str(k).lower() for k in model_input.keys()}
    else:
        keys = set()
        if hasattr(model_input, "__dict__"):
            keys.update(str(k).lower() for k in vars(model_input).keys())
        for cls in type(model_input).__mro__:
            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                keys.add(slots.lower())
            else:
                keys.update(str(s).lower() for s in slots)
    leaked = sorted(keys & FORBIDDEN_MODEL_INPUT_FIELDS)
    if leaked:
        raise OrderValidationError(
            f"Trap 2 violation: model input leaks forbidden metadata fields {leaked}"
        )
    if not isinstance(model_input, ModelInputOrder) and "adj" not in keys:
        raise OrderValidationError("Trap 2 violation: model input missing 'adj' adjacency field")
    return {"passed": True, "fields": sorted(keys)}


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = math.fsum(xs) / float(n)
    my = math.fsum(ys) / float(n)
    sxx = math.fsum((x - mx) * (x - mx) for x in xs)
    syy = math.fsum((y - my) * (y - my) for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return 0.0
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def _edge_gap_stats(item: Any) -> tuple[float, float, float]:
    """Exact index-gap bandwidth statistic ``mean(|i - j| : A[i,j] == 1)`` vs uniform-permutation null.

    Under a uniform random permutation of ``0..N-1``, exact mean is ``(N + 1) / 3`` and exact
    variance for any directed simple graph with ``m = |E|`` edges and total vertex degrees
    ``d_tot(v) = indeg(v) + outdeg(v)`` is:
      ``Var(G) = (m * v0 + c_adj * v1 + c_disj * v2) / m^2``,
    with ``v0 = (N+1)(N-2)/18``, ``v1 = (N+1)(N-8)/180``, ``v2 = -(N+1)/45``,
    ``c_adj = sum_v d_tot(v)(d_tot(v) - 1)``, ``c_disj = m(m - 1) - c_adj``.
    """
    adj = item
    if isinstance(item, CausalOrderSample):
        adj = item.adj if item.adj is not None else item.future_masks
    elif isinstance(item, ModelInputOrder):
        adj = item.adj

    if _is_torch_tensor(adj):
        import torch

        b = adj.to(torch.bool)
        n = int(b.shape[0])
        if n < 4:
            return 0.0, (n + 1.0) / 3.0, 0.0
        nz = torch.nonzero(b, as_tuple=False)
        m_edges = int(nz.shape[0])
        if m_edges == 0:
            return 0.0, (n + 1.0) / 3.0, 0.0
        gap_sum = float(torch.abs(nz[:, 0] - nz[:, 1]).sum().item())
        deg_tot = (b.sum(dim=1) + b.sum(dim=0)).to(torch.int64)
        c_adj = float((deg_tot * (deg_tot - 1)).sum().item())
    elif _is_numpy_array(adj):
        import numpy as np

        b = adj.astype(np.bool_, copy=False)
        n = int(b.shape[0])
        if n < 4:
            return 0.0, (n + 1.0) / 3.0, 0.0
        rows, cols = np.nonzero(b)
        m_edges = int(rows.size)
        if m_edges == 0:
            return 0.0, (n + 1.0) / 3.0, 0.0
        gap_sum = float(np.abs(rows - cols).sum())
        deg_tot = b.sum(axis=1, dtype=np.int64) + b.sum(axis=0, dtype=np.int64)
        c_adj = float(np.sum(deg_tot * (deg_tot - 1)))
    else:
        n, masks = adj_to_bitsets(adj)
        if n < 4:
            return 0.0, (n + 1.0) / 3.0, 0.0
        out_d = [m.bit_count() for m in masks]
        in_d = [0] * n
        gap_sum_int = 0
        for i, m in enumerate(masks):
            rem = m
            while rem:
                lsb = rem & -rem
                j = lsb.bit_length() - 1
                rem ^= lsb
                in_d[j] += 1
                gap_sum_int += abs(i - j)
        m_edges = sum(out_d)
        if m_edges == 0:
            return 0.0, (n + 1.0) / 3.0, 0.0
        gap_sum = float(gap_sum_int)
        c_adj = float(sum((o + i) * (o + i - 1) for o, i in zip(out_d, in_d)))

    mean_gap = gap_sum / float(m_edges)
    null_mu = (n + 1.0) / 3.0
    c_disj = float(m_edges * (m_edges - 1)) - c_adj
    v0 = (n + 1.0) * (n - 2.0) / 18.0
    v1 = (n + 1.0) * (n - 8.0) / 180.0
    v2 = -(n + 1.0) / 45.0
    var_g = (float(m_edges) * v0 + c_adj * v1 + c_disj * v2) / float(m_edges * m_edges)
    if var_g <= 1e-18:
        return mean_gap, null_mu, 0.0
    return mean_gap, null_mu, (mean_gap - null_mu) / math.sqrt(var_g)


def _evaluate_order_leak_group(
    items: Sequence[Any],
    *,
    max_z_score: float,
    max_chi2_z: float,
) -> dict[str, Any]:
    r_rank_list: list[float] = []
    r_depth_list: list[float] = []
    r_fold_rank_list: list[float] = []
    r_fold_depth_list: list[float] = []
    z_rank_list: list[float] = []
    z_depth_list: list[float] = []
    z_fold_rank_list: list[float] = []
    z_fold_depth_list: list[float] = []
    z_gap_list: list[float] = []
    mean_gap_ratio_list: list[float] = []

    for item in items:
        inv = compute_order_invariants(item)
        n = inv["n_elements"]
        if n < 3:
            continue
        idx = [float(i) for i in range(n)]
        mid_idx = 0.5 * float(n - 1)
        folded_idx = [abs(float(i) - mid_idx) for i in range(n)]
        rank_score = [float(ind - outd) for ind, outd in zip(inv["in_degrees"], inv["out_degrees"])]
        depth_score = [float(d) for d in inv["topo_depth"]]
        rr = _pearson_corr(idx, rank_score)
        rd = _pearson_corr(idx, depth_score)
        rfr = _pearson_corr(folded_idx, rank_score)
        rfd = _pearson_corr(folded_idx, depth_score)
        scale = math.sqrt(float(n - 1))
        r_rank_list.append(rr)
        r_depth_list.append(rd)
        r_fold_rank_list.append(rfr)
        r_fold_depth_list.append(rfd)
        z_rank_list.append(rr * scale)
        z_depth_list.append(rd * scale)
        z_fold_rank_list.append(rfr * scale)
        z_fold_depth_list.append(rfd * scale)

        mg, null_mu, zg = _edge_gap_stats(item)
        z_gap_list.append(zg)
        if null_mu > 0.0 and mg > 0.0:
            mean_gap_ratio_list.append(mg / null_mu)

    m = len(z_rank_list)
    if m == 0:
        return {"passed": True, "n_orders": 0, "reason": "all_trivial"}

    inv_sqrt_m = 1.0 / math.sqrt(float(m))
    z_signed_rank = math.fsum(z_rank_list) * inv_sqrt_m
    z_signed_depth = math.fsum(z_depth_list) * inv_sqrt_m
    z_signed_fold_rank = math.fsum(z_fold_rank_list) * inv_sqrt_m
    z_signed_fold_depth = math.fsum(z_fold_depth_list) * inv_sqrt_m
    z_signed_gap = math.fsum(z_gap_list) * inv_sqrt_m

    def _chi2_z(zs: Sequence[float]) -> float:
        # Wilson-Hilferty cube-root normal transform of chi2(df=m): exact 5-sigma tail down to m=2
        q_val = math.fsum(z * z for z in zs)
        if q_val <= 0.0:
            return -10.0
        c = 2.0 / (9.0 * float(m))
        return (((q_val / float(m)) ** (1.0 / 3.0)) - (1.0 - c)) / math.sqrt(c)

    chi2_z_rank = _chi2_z(z_rank_list)
    chi2_z_depth = _chi2_z(z_depth_list)
    chi2_z_fold_rank = _chi2_z(z_fold_rank_list)
    chi2_z_fold_depth = _chi2_z(z_fold_depth_list)
    chi2_z_gap = _chi2_z(z_gap_list)

    linear_leak = abs(z_signed_rank) > max_z_score or abs(z_signed_depth) > max_z_score
    folded_or_gap_leak = (
        abs(z_signed_fold_rank) > max_z_score
        or abs(z_signed_fold_depth) > max_z_score
        or abs(z_signed_gap) > max_z_score
    )
    if m > 1:
        linear_leak = linear_leak or chi2_z_rank > max_chi2_z or chi2_z_depth > max_chi2_z
        folded_or_gap_leak = (
            folded_or_gap_leak
            or chi2_z_fold_rank > max_chi2_z
            or chi2_z_fold_depth > max_chi2_z
            or chi2_z_gap > max_chi2_z
        )

    return {
        "passed": not (linear_leak or folded_or_gap_leak),
        "linear_leak": linear_leak,
        "folded_or_gap_leak": folded_or_gap_leak,
        "n_orders": m,
        "mean_r_rank": math.fsum(r_rank_list) / float(m),
        "mean_r_depth": math.fsum(r_depth_list) / float(m),
        "max_abs_r_rank": max(abs(r) for r in r_rank_list),
        "max_abs_r_depth": max(abs(r) for r in r_depth_list),
        "mean_r_fold_rank": math.fsum(r_fold_rank_list) / float(m),
        "mean_r_fold_depth": math.fsum(r_fold_depth_list) / float(m),
        "mean_gap_over_null": (
            math.fsum(mean_gap_ratio_list) / float(len(mean_gap_ratio_list)) if mean_gap_ratio_list else 1.0
        ),
        "z_signed_rank": z_signed_rank,
        "z_signed_depth": z_signed_depth,
        "z_signed_fold_rank": z_signed_fold_rank,
        "z_signed_fold_depth": z_signed_fold_depth,
        "z_signed_gap": z_signed_gap,
        "chi2_z_rank": chi2_z_rank,
        "chi2_z_depth": chi2_z_depth,
        "chi2_z_fold_rank": chi2_z_fold_rank,
        "chi2_z_fold_depth": chi2_z_fold_depth,
        "chi2_z_gap": chi2_z_gap,
        "max_z_score": max_z_score,
        "max_chi2_z": max_chi2_z,
    }


def validate_no_order_leak(
    adj_list: Sequence[Any],
    *,
    families: Sequence[str] | None = None,
    max_z_score: float = 4.0,
    max_chi2_z: float = 5.0,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Verify row-index ordering correlates only at chance (linear, folded-center, and edge-gap).

    Checks BOTH pooled AND per-family (when ``families`` is passed or items are
    ``CausalOrderSample``s):
      1. Linear Pearson ``r`` between vertex index ``i`` and causal rank (``indeg - outdeg``)
         or topological depth (exact permutation mean ``0``, variance ``1/(N-1)``).
      2. Folded-center Pearson ``r`` between ``|i - (N-1)/2|`` and causal rank / depth
         (catches symmetric/palindrome index leaks with linear ``r == 0``).
      3. Exact edge-gap bandwidth ``mean(|i - j| : A[i,j] == 1)`` vs exact null ``(N + 1) / 3``
         with exact 3-term permutation variance.
    """
    if isinstance(adj_list, (ModelInputOrder, CausalOrderSample)) or _is_numpy_array(adj_list) or _is_torch_tensor(adj_list):
        items: list[Any] = [adj_list]
    else:
        items = list(adj_list)

    if not items:
        raise OrderValidationError("validate_no_order_leak requires at least one adjacency matrix")

    if families is not None:
        if len(families) != len(items):
            raise OrderValidationError(
                f"validate_no_order_leak families length {len(families)} != adj_list length {len(items)}"
            )
        fam_labels: list[str] | None = [str(f) for f in families]
    elif all(isinstance(it, CausalOrderSample) for it in items):
        fam_labels = [str(it.family) for it in items]
    else:
        fam_labels = None

    pooled = _evaluate_order_leak_group(items, max_z_score=max_z_score, max_chi2_z=max_chi2_z)
    per_family: dict[str, dict[str, Any]] = {}
    failed_families: list[str] = []
    if fam_labels is not None:
        buckets: dict[str, list[Any]] = {}
        for it, fam in zip(items, fam_labels):
            buckets.setdefault(fam, []).append(it)
        for fam, sub in sorted(buckets.items()):
            sub_rep = _evaluate_order_leak_group(sub, max_z_score=max_z_score, max_chi2_z=max_chi2_z)
            per_family[fam] = sub_rep
            if not sub_rep["passed"]:
                failed_families.append(fam)

    leak_detected = (not pooled["passed"]) or bool(failed_families)
    report: dict[str, Any] = {
        **pooled,
        "passed": not leak_detected,
        "pooled_passed": pooled["passed"],
        "per_family": per_family,
        "failed_families": failed_families,
    }
    if fail_closed and leak_detected:
        raise OrderValidationError(
            "Trap 2 violation: vertex-index ordering leaks causal structure "
            f"(z_rank={pooled.get('z_signed_rank', 0.0):.2f}, "
            f"z_depth={pooled.get('z_signed_depth', 0.0):.2f}, "
            f"z_fold_rank={pooled.get('z_signed_fold_rank', 0.0):.2f}, "
            f"z_gap={pooled.get('z_signed_gap', 0.0):.2f}, "
            f"failed_families={failed_families})"
        )
    return report


# ---------------------------------------------------------------------------
# Trap 3 & Trap 1 Guards: No Smooth-Density Fakes & Strict Equal-N / f2 Matching
# ---------------------------------------------------------------------------
def assert_valid_family_label(
    family: str,
    label: int,
    *,
    smooth_density_only: bool = False,
) -> dict[str, Any]:
    """Enforce Trap 3 (no smooth-density flat fakes) and canonical spacetime/fake labels."""
    fam = str(family).strip().lower()
    if label not in (0, 1):
        raise OrderValidationError(f"Label must be 0 or 1, got {label!r}")
    if smooth_density_only and label == 0:
        raise OrderValidationError(
            "Trap 3 violation: uneven smooth density in flat space is conformally equivalent "
            "to a curved spacetime metric and must never be labeled as a fake (label=0)"
        )
    if label == 0 and (fam in FORBIDDEN_SMOOTH_DENSITY_FAKE_NAMES or _SMOOTH_DENSITY_FAKE_RE.search(fam)):
        raise OrderValidationError(
            f"Trap 3 violation: smooth-density flat family {family!r} cannot be labeled as fake (label=0)"
        )
    if fam in SPACETIME_FAMILIES:
        if label != 1:
            raise OrderValidationError(f"Spacetime family {family!r} must have label=1, got {label}")
        return {"valid": True, "family": fam, "label": 1}
    if fam in NON_SPACETIME_TRAIN_FAMILIES:
        if label != 0:
            raise OrderValidationError(f"Non-spacetime family {family!r} must have label=0, got {label}")
        return {"valid": True, "family": fam, "label": 0}
    raise OrderValidationError(f"Unknown ORDER training family {family!r}")


def _roc_auc_tie_aware(neg_scores: Sequence[float], pos_scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney ROC-AUC in pure Python stdlib."""
    n0 = len(neg_scores)
    n1 = len(pos_scores)
    if n0 == 0 or n1 == 0:
        return 0.5
    tagged = [(float(v), 0) for v in neg_scores] + [(float(v), 1) for v in pos_scores]
    tagged.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    total = n0 + n1
    while i < total:
        j = i + 1
        while j < total and tagged[j][0] == tagged[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if tagged[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    u_stat = rank_sum_pos - 0.5 * n1 * (n1 + 1)
    return u_stat / float(n0 * n1)


def _ks_two_sample(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic ``sup |F_x(t) - F_y(t)|``."""
    nx = len(xs)
    ny = len(ys)
    if nx == 0 or ny == 0:
        return 0.0
    sx = sorted(float(v) for v in xs)
    sy = sorted(float(v) for v in ys)
    ix = 0
    iy = 0
    max_diff = 0.0
    while ix < nx or iy < ny:
        if iy >= ny or (ix < nx and sx[ix] < sy[iy]):
            val = sx[ix]
        elif ix >= nx or sy[iy] < sx[ix]:
            val = sy[iy]
        else:
            val = sx[ix]
        while ix < nx and sx[ix] <= val:
            ix += 1
        while iy < ny and sy[iy] <= val:
            iy += 1
        diff = abs((ix / float(nx)) - (iy / float(ny)))
        if diff > max_diff:
            max_diff = diff
    return max_diff


def audit_f2_distribution_separability(
    f2_space: Sequence[float],
    f2_fake: Sequence[float],
    *,
    n_bins: int = 8,
    n_folds: int = 5,
    seed: int = 20270101,
    max_nonlinear_auc: float | None = None,
) -> dict[str, Any]:
    """Audit linear & nonlinear ``f2``-only separability (catches spread/variance/bimodality leaks).

    Evaluates:
      1. Tie-aware linear ROC-AUC of raw ``f2``.
      2. Out-of-fold stratified CV quantile-histogram log-density-ratio ROC-AUC.
      3. Out-of-fold stratified CV center-distance stump (``-|f2 - mu_space|``) ROC-AUC.
      4. Exact two-sample Kolmogorov-Smirnov statistic ``D_KS``.
    """
    sp = [float(v) for v in f2_space]
    fk = [float(v) for v in f2_fake]
    if not sp or not fk:
        raise OrderValidationError("audit_f2_distribution_separability requires non-empty sequences")

    lin_auc = _roc_auc_tie_aware(fk, sp)
    lin_auc_sym = max(lin_auc, 1.0 - lin_auc)
    ks_stat = _ks_two_sample(sp, fk)

    k_folds = min(max(2, int(n_folds)), len(sp), len(fk))
    if k_folds < 2:
        hist_auc = lin_auc_sym
        stump_auc = lin_auc_sym
    else:
        rng = random.Random(int(seed))
        sp_idx = list(range(len(sp)))
        fk_idx = list(range(len(fk)))
        rng.shuffle(sp_idx)
        rng.shuffle(fk_idx)
        sp_folds = [sp_idx[f::k_folds] for f in range(k_folds)]
        fk_folds = [fk_idx[f::k_folds] for f in range(k_folds)]

        oof_hist_sp: list[float] = []
        oof_hist_fk: list[float] = []
        oof_stump_sp: list[float] = []
        oof_stump_fk: list[float] = []

        for f in range(k_folds):
            tr_sp = [sp[i] for j in range(k_folds) if j != f for i in sp_folds[j]]
            tr_fk = [fk[i] for j in range(k_folds) if j != f for i in fk_folds[j]]
            va_sp = [sp[i] for i in sp_folds[f]]
            va_fk = [fk[i] for i in fk_folds[f]]

            # 1. Quantile-binned histogram log-density ratio (Laplace +0.5 smoothing)
            pooled_tr = sorted(tr_sp + tr_fk)
            eff_bins = max(2, min(int(n_bins), len(pooled_tr) // 4))
            edges = [
                pooled_tr[min(len(pooled_tr) - 1, int(round(b * (len(pooled_tr) - 1) / float(eff_bins))))]
                for b in range(1, eff_bins)
            ]

            def _bin_of(val: float) -> int:
                lo_b, hi_b = 0, len(edges)
                while lo_b < hi_b:
                    mid_b = (lo_b + hi_b) // 2
                    if val <= edges[mid_b]:
                        hi_b = mid_b
                    else:
                        lo_b = mid_b + 1
                return lo_b

            c_sp = [0.5] * eff_bins
            c_fk = [0.5] * eff_bins
            for v in tr_sp:
                c_sp[_bin_of(v)] += 1.0
            for v in tr_fk:
                c_fk[_bin_of(v)] += 1.0
            tot_sp = math.fsum(c_sp)
            tot_fk = math.fsum(c_fk)
            llr_bin = [math.log((c_sp[b] / tot_sp) / (c_fk[b] / tot_fk)) for b in range(eff_bins)]

            for v in va_sp:
                oof_hist_sp.append(llr_bin[_bin_of(v)])
            for v in va_fk:
                oof_hist_fk.append(llr_bin[_bin_of(v)])

            # 2. Spread-sensitive distance-from-center stump (-|f2 - mu_space_train| with train sign)
            mu_tr = math.fsum(tr_sp) / float(len(tr_sp))
            mean_d_sp = math.fsum(abs(v - mu_tr) for v in tr_sp) / float(len(tr_sp))
            mean_d_fk = math.fsum(abs(v - mu_tr) for v in tr_fk) / float(len(tr_fk))
            sign = -1.0 if mean_d_sp <= mean_d_fk else 1.0
            for v in va_sp:
                oof_stump_sp.append(sign * abs(v - mu_tr))
            for v in va_fk:
                oof_stump_fk.append(sign * abs(v - mu_tr))

        hist_auc = _roc_auc_tie_aware(oof_hist_fk, oof_hist_sp)
        stump_auc = _roc_auc_tie_aware(oof_stump_fk, oof_stump_sp)

    nonlinear_max = max(lin_auc_sym, hist_auc, stump_auc)
    passed = True if max_nonlinear_auc is None else (nonlinear_max <= max_nonlinear_auc)
    report = {
        "passed": passed,
        "n_space": len(sp),
        "n_fake": len(fk),
        "linear_auc": lin_auc,
        "linear_auc_sym": lin_auc_sym,
        "hist_cv_auc": hist_auc,
        "stump_cv_auc": stump_auc,
        "nonlinear_max_auc": nonlinear_max,
        "ks_stat": ks_stat,
        "max_nonlinear_auc": max_nonlinear_auc,
    }
    if not passed:
        raise OrderValidationError(
            f"Trap 1 distribution leak: f2-only nonlinear AUC={nonlinear_max:.4f} > {max_nonlinear_auc:.4f} "
            f"(lin={lin_auc_sym:.4f}, hist_cv={hist_auc:.4f}, stump_cv={stump_auc:.4f}, ks={ks_stat:.4f})"
        )
    return report


def assert_trap1_matched_comparison(
    spacetime_samples: Sequence[CausalOrderSample],
    fake_samples: Sequence[CausalOrderSample],
    *,
    max_mean_f2_diff: float | None = None,
    check_per_family: bool = True,
    paired_spacetime: bool = False,
    max_nonlinear_auc: float | None = None,
) -> dict[str, Any]:
    """Enforce Trap 1: identical vertex count ``N``, tightened pooled & per-family ``f2`` matching.

    When ``paired_spacetime=True`` (for 1:1 paired batches where ``fake_samples[i]`` was matched
    to ``spacetime_samples[i]``), each fake family's mean ``f2`` is compared strictly against its
    own paired spacetime subset's mean ``f2`` using the exact same threshold ``max_mean_f2_diff``
    (zero threshold loosening), while also enforcing pooled matching and reporting pooled deltas.
    """
    if not spacetime_samples or not fake_samples:
        raise OrderValidationError("Trap 1 check requires non-empty spacetime and fake batches")

    n_ref = spacetime_samples[0].n_elements
    if max_mean_f2_diff is None:
        max_mean_f2_diff = MAX_MATCHED_F2_TOL_LARGE_N if n_ref >= 1024 else MAX_MATCHED_F2_TOL_SMALL_N

    for s in spacetime_samples:
        assert_valid_family_label(s.family, s.label)
        if s.label != 1:
            raise OrderValidationError(f"Expected spacetime label=1, got {s.label}")
        if s.n_elements != n_ref:
            raise OrderValidationError(
                f"Trap 1 violation: mixed sizes within spacetime batch ({s.n_elements} != {n_ref})"
            )
    for f in fake_samples:
        assert_valid_family_label(f.family, f.label)
        if f.label != 0:
            raise OrderValidationError(f"Expected fake label=0, got {f.label}")
        if f.n_elements != n_ref:
            raise OrderValidationError(
                f"Trap 1 violation: fake size {f.n_elements} != spacetime size {n_ref}"
            )

    sp_f2s = [s.f2 for s in spacetime_samples]
    fk_f2s = [f.f2 for f in fake_samples]
    mean_f2_space = math.fsum(sp_f2s) / float(len(sp_f2s))
    mean_f2_fake = math.fsum(fk_f2s) / float(len(fk_f2s))
    delta_f2 = abs(mean_f2_space - mean_f2_fake)
    if delta_f2 > max_mean_f2_diff:
        raise OrderValidationError(
            f"Trap 1 violation: |mean(f2_space) - mean(f2_fake)| = {delta_f2:.5f} > {max_mean_f2_diff:.5f} "
            f"(space={mean_f2_space:.5f}, fake={mean_f2_fake:.5f})"
        )

    per_fake_family: dict[str, dict[str, float]] = {}
    if check_per_family:
        if paired_spacetime and len(spacetime_samples) != len(fake_samples):
            raise OrderValidationError(
                f"Trap 1 paired_spacetime=True requires equal batch sizes "
                f"({len(spacetime_samples)} != {len(fake_samples)})"
            )
        by_fam_fk: dict[str, list[float]] = {}
        by_fam_sp: dict[str, list[float]] = {}
        for idx, f in enumerate(fake_samples):
            by_fam_fk.setdefault(f.family, []).append(f.f2)
            if paired_spacetime:
                by_fam_sp.setdefault(f.family, []).append(spacetime_samples[idx].f2)
        for fam, vals in sorted(by_fam_fk.items()):
            mf = math.fsum(vals) / float(len(vals))
            ref_mean = (
                math.fsum(by_fam_sp[fam]) / float(len(by_fam_sp[fam]))
                if paired_spacetime
                else mean_f2_space
            )
            df = abs(ref_mean - mf)
            per_fake_family[fam] = {
                "count": float(len(vals)),
                "mean_f2": mf,
                "reference_spacetime_mean_f2": ref_mean,
                "abs_delta_f2": df,
                "pooled_abs_delta_f2": abs(mean_f2_space - mf),
            }
            if df > max_mean_f2_diff:
                raise OrderValidationError(
                    f"Trap 1 per-family violation for {fam!r}: |ref_mean_f2 - mean(f2_{fam})| = "
                    f"{df:.5f} > {max_mean_f2_diff:.5f} (ref={ref_mean:.5f}, {fam}={mf:.5f}, paired={paired_spacetime})"
                )

    f2_dist_audit = audit_f2_distribution_separability(
        sp_f2s, fk_f2s, max_nonlinear_auc=max_nonlinear_auc
    )
    return {
        "passed": True,
        "n_elements": n_ref,
        "n_spacetime": len(spacetime_samples),
        "n_fake": len(fake_samples),
        "paired_spacetime": bool(paired_spacetime),
        "mean_f2_spacetime": mean_f2_space,
        "mean_f2_fake": mean_f2_fake,
        "abs_delta_f2": delta_f2,
        "tolerance": max_mean_f2_diff,
        "per_fake_family": per_fake_family,
        "f2_distribution_audit": f2_dist_audit,
    }


def assert_trap1_paired_families(
    pairs: Sequence[tuple[CausalOrderSample, CausalOrderSample]],
    *,
    max_mean_f2_diff: float | None = None,
    max_nonlinear_auc: float | None = None,
) -> dict[str, Any]:
    """Enforce Trap 1 on 1:1 ``(spacetime, fake)`` pairs, auditing each fake family against its paired spacetimes."""
    if not pairs:
        raise OrderValidationError("assert_trap1_paired_families requires at least one (spacetime, fake) pair")
    sp_samples = [sp for sp, _ in pairs]
    fk_samples = [fk for _, fk in pairs]
    return assert_trap1_matched_comparison(
        sp_samples,
        fk_samples,
        max_mean_f2_diff=max_mean_f2_diff,
        check_per_family=True,
        paired_spacetime=True,
        max_nonlinear_auc=max_nonlinear_auc,
    )


# ---------------------------------------------------------------------------
# Exact Geometry & Volume Formulas (Flat, de Sitter, Anti-de Sitter in d = 2..5)
# ---------------------------------------------------------------------------
def unit_ball_volume(spatial_dim: int) -> float:
    """Exact Euclidean volume ``omega_s = pi^(s/2) / Gamma(s/2 + 1)`` of the unit ``s``-ball."""
    if spatial_dim < 0:
        raise ValueError(f"spatial_dim must be >= 0, got {spatial_dim}")
    if spatial_dim == 0:
        return 1.0
    return (math.pi ** (0.5 * spatial_dim)) / math.gamma(0.5 * spatial_dim + 1.0)


def flat_diamond_volume(dim: int, length_flat: float) -> float:
    """Exact ``d``-volume of a ``d``-dimensional flat Minkowski causal diamond of height ``L``."""
    if dim not in TRAIN_DIMS:
        raise OrderValidationError(f"dim must be in {TRAIN_DIMS}, got {dim}")
    if length_flat < 0.0:
        raise ValueError(f"length_flat must be >= 0, got {length_flat}")
    omega = unit_ball_volume(dim - 1)
    return (omega / (float(dim) * (2.0 ** (dim - 1)))) * (length_flat ** dim)


def _ds_half_integral_lo(dim: int, w: float) -> float:
    """Exact ``int_0^w t^(d-1)/(1+t) dt`` with cancellation-free Taylor branch for small ``w``."""
    if w <= 0.0:
        return 0.0
    if w <= 0.2:
        total = 0.0
        term = w ** dim
        for m in range(32):
            add = term / float(dim + m)
            total += add if (m % 2 == 0) else -add
            if abs(add) <= 1e-17 * max(abs(total), 1e-300):
                break
            term *= w
        return total
    poly = 0.0
    wk = w
    for k in range(1, dim):
        poly += (wk / float(k)) if ((k - 1) % 2 == 0) else -(wk / float(k))
        wk *= w
    val = math.log1p(w) - poly
    return val if ((dim - 1) % 2 == 0) else -val


def _ds_half_integral_hi(dim: int, v: float) -> float:
    """Exact ``int_0^v t^(d-1)/(1-t) dt`` for ``0 <= v < 1`` (all-positive series for small ``v``)."""
    if v <= 0.0:
        return 0.0
    if v <= 0.2:
        total = 0.0
        term = v ** dim
        for m in range(36):
            add = term / float(dim + m)
            total += add
            if add <= 1e-17 * max(total, 1e-300):
                break
            term *= v
        return total
    poly = 0.0
    vk = v
    for k in range(1, dim):
        poly += vk / float(k)
        vk *= v
    return -math.log1p(-v) - poly


def desitter_diamond_volume(dim: int, h_tau: float, H: float = 1.0) -> float:
    """Exact ``d``-volume of upright ``dS_d`` causal diamond with dimensionless curvature ``H*tau``."""
    if dim not in TRAIN_DIMS:
        raise OrderValidationError(f"dim must be in {TRAIN_DIMS}, got {dim}")
    if H <= 0.0:
        raise ValueError(f"Hubble parameter H must be > 0, got {H}")
    if h_tau < 0.0:
        raise ValueError(f"h_tau must be >= 0, got {h_tau}")
    if h_tau == 0.0:
        return 0.0
    gamma = math.tanh(0.5 * h_tau)
    omega = unit_ball_volume(dim - 1)
    return (omega / (H ** dim)) * (_ds_half_integral_lo(dim, gamma) + _ds_half_integral_hi(dim, gamma))


def matched_flat_diamond_length_nd(dim: int, h_tau: float, H: float = 1.0) -> float:
    """Exact flat Minkowski diamond height ``L_flat`` satisfying ``V_flat(L_flat) == V_dS(h_tau)``."""
    if h_tau <= 0.0:
        return 1.0
    v_ds = desitter_diamond_volume(dim, h_tau, H=H)
    omega = unit_ball_volume(dim - 1)
    return ((float(dim) * (2.0 ** (dim - 1)) * v_ds) / omega) ** (1.0 / float(dim))


def invert_desitter_nd_time_cdf(u: float, dim: int, eta_p: float, eta_q: float = -1.0) -> float:
    """Invert exact marginal conformal-time CDF on ``dS_d`` diamond to ``< 1e-15`` in FP64."""
    if not (0.0 <= u <= 1.0):
        raise ValueError(f"u must lie in [0, 1], got {u}")
    eta_m = 0.5 * (eta_p + eta_q)
    gamma = (eta_q - eta_p) / (-(eta_p + eta_q))
    w_lo = _ds_half_integral_lo(dim, gamma)
    w_hi = _ds_half_integral_hi(dim, gamma)
    w_tot = w_lo + w_hi
    target = u * w_tot

    if target <= w_lo:
        # Solve _ds_half_integral_lo(dim, w) = target for w in [0, gamma]
        lo, hi = 0.0, gamma
        frac = max(0.0, min(1.0, target / max(w_lo, 1e-300)))
        w = gamma * (frac ** (1.0 / float(dim)))
        for _ in range(32):
            val = _ds_half_integral_lo(dim, w) - target
            if abs(val) <= 1e-15 * w_tot:
                break
            if val < 0.0:
                lo = w
            else:
                hi = w
            deriv = (w ** (dim - 1)) / (1.0 + w)
            nxt = w - val / deriv if deriv > 1e-300 else 0.5 * (lo + hi)
            w = nxt if (lo < nxt < hi) else 0.5 * (lo + hi)
        # w = (eta - eta_p) / (-eta) => eta = eta_p / (1 + w)
        return eta_p / (1.0 + w)

    # Upper half: target_from_top = w_tot - target in [0, w_hi]
    target_top = max(0.0, w_tot - target)
    lo, hi = 0.0, gamma
    frac = max(0.0, min(1.0, target_top / max(w_hi, 1e-300)))
    v = gamma * (frac ** (1.0 / float(dim)))
    for _ in range(32):
        val = _ds_half_integral_hi(dim, v) - target_top
        if abs(val) <= 1e-15 * w_tot:
            break
        if val < 0.0:
            lo = v
        else:
            hi = v
        deriv = (v ** (dim - 1)) / (1.0 - v)
        nxt = v - val / deriv if deriv > 1e-300 else 0.5 * (lo + hi)
        v = nxt if (lo < nxt < hi) else 0.5 * (lo + hi)
    # v = (eta_q - eta) / (-eta) => eta = eta_q / (1 - v)
    return eta_q / (1.0 - v)


def _sample_power_law_inv_cdf(u: float, a: float, b: float, dim: int) -> float:
    """Exact inverse CDF of density proportional to ``z^(-dim)`` on ``[a, b]`` (``0 < a < b``)."""
    p = float(dim - 1)
    ap = a ** (-p)
    bp = b ** (-p)
    val = ap * (1.0 - u) + bp * u
    return val ** (-1.0 / p)


def _ads_cone_slice_integral(k_perp: int, delta: float, radius: float) -> float:
    """Exact ``I_k(delta, R) = int_delta^R (s^2 - delta^2)^(k/2) ds`` for ``k in {0, 1, 2, 3}``."""
    if delta >= radius:
        return 0.0
    if k_perp == 0:
        return radius - delta
    if k_perp == 1:
        root = math.sqrt(max(0.0, radius * radius - delta * delta))
        if delta <= 0.0:
            return 0.5 * radius * radius
        return 0.5 * (radius * root - delta * delta * math.acosh(radius / delta))
    if k_perp == 2:
        diff = radius - delta
        return (diff * diff * (radius + 2.0 * delta)) / 3.0
    if k_perp == 3:
        root = math.sqrt(max(0.0, radius * radius - delta * delta))
        if delta <= 0.0:
            return 0.25 * (radius ** 4)
        return 0.125 * (
            radius * (2.0 * radius * radius - 5.0 * delta * delta) * root
            + 3.0 * (delta ** 4) * math.acosh(radius / delta)
        )
    raise OrderValidationError(f"Unsupported AdS transverse dimension k_perp={k_perp}")


def _build_ads_z_envelope(
    dim: int,
    z_c: float,
    radius: float,
    mode: str,
    n_bins_left: int = 64,
    n_bins_right: int = 32,
) -> tuple[list[tuple[float, float, float]], list[float]]:
    """Build exact piecewise majorizing envelope ``g_max(bin) * z^(-d)`` for AdS ``z`` sampling."""
    z_min = z_c - radius
    z_max = z_c + radius
    if z_min <= 0.0:
        raise OrderValidationError(f"AdS region must stay strictly bounded away from z=0 (z_min={z_min})")

    k_perp = dim - 2

    def g_fn(delta: float) -> float:
        if delta >= radius:
            return 0.0
        if mode == "double_cone":
            return _ads_cone_slice_integral(k_perp, delta, radius)
        if mode == "ball":
            return max(0.0, radius * radius - delta * delta) ** (0.5 * k_perp)
        raise OrderValidationError(f"Unsupported AdS envelope mode {mode!r}")

    # Log-spaced edges on [z_min, z_c] and [z_c, z_max] so z^{-d} is tightly resolved near z_min
    edges: list[float] = []
    log_min = math.log(z_min)
    log_c = math.log(z_c)
    log_max = math.log(z_max)
    for i in range(n_bins_left):
        edges.append(math.exp(log_min + (log_c - log_min) * (i / float(n_bins_left))))
    edges.append(z_c)
    for i in range(1, n_bins_right + 1):
        edges.append(math.exp(log_c + (log_max - log_c) * (i / float(n_bins_right))))
    edges[0] = z_min
    edges[-1] = z_max

    bins: list[tuple[float, float, float]] = []
    cum_w: list[float] = []
    running = 0.0
    p = float(dim - 1)
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= z_c + 1e-15:
            # On [a, b] <= z_c, delta = z_c - z decreases with z, so g(delta) increases -> max at z = b
            g_max = g_fn(max(0.0, z_c - b))
        else:
            # On [a, b] >= z_c, delta = z - z_c increases with z, so g(delta) decreases -> max at z = a
            g_max = g_fn(max(0.0, a - z_c))
        z_int = (a ** (-p) - b ** (-p)) / p
        w = g_max * z_int
        bins.append((a, b, g_max))
        running += w
        cum_w.append(running)
    if running <= 0.0:
        raise OrderValidationError("Degenerate AdS envelope weight")
    cum_w = [cw / running for cw in cum_w]
    cum_w[-1] = 1.0
    return bins, cum_w


def _bisect_cdf(cum_w: Sequence[float], u: float) -> int:
    lo, hi = 0, len(cum_w) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cum_w[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _sample_unit_ball_stdlib(rng: random.Random, s_dim: int, radius: float) -> tuple[float, ...]:
    """Exact uniform point in Euclidean ``s_dim``-ball of given ``radius`` (pure stdlib)."""
    if s_dim <= 0:
        return ()
    if s_dim == 1:
        return ((2.0 * rng.random() - 1.0) * radius,)
    while True:
        vec = [rng.gauss(0.0, 1.0) for _ in range(s_dim)]
        norm2 = math.fsum(v * v for v in vec)
        if norm2 > 1e-30:
            r = radius * (rng.random() ** (1.0 / float(s_dim)))
            scale = r / math.sqrt(norm2)
            return tuple(v * scale for v in vec)


# ---------------------------------------------------------------------------
# Spacetime Coordinate Samplers (Pure Python Reference + Vectorized NumPy / Torch)
# ---------------------------------------------------------------------------
def _validate_spacetime_args(n_pts: int, dim: int, region: str) -> None:
    if n_pts < 2:
        raise OrderValidationError(f"n_pts must be >= 2, got {n_pts}")
    if dim not in TRAIN_DIMS:
        raise OrderValidationError(f"dim must be in {TRAIN_DIMS}, got {dim}")
    if region not in TRAIN_REGIONS:
        raise OrderValidationError(f"region must be in {TRAIN_REGIONS}, got {region!r}")


def sample_flat_coords(
    n_pts: int,
    dim: int,
    region: str,
    seed: int,
    *,
    length: float = 1.0,
    aspect: float = DEFAULT_SLAB_ASPECT,
    backend: str = "python",
) -> Any:
    """Sample ``n_pts`` i.i.d. uniform-volume coordinates in ``d``-dim flat Minkowski space.

    Returns time-sorted coordinates: ``list[tuple[float, ...]]`` (python), ``(N, d)`` float64
    NumPy array, or ``(N, d)`` float64 PyTorch tensor.
    """
    _validate_spacetime_args(n_pts, dim, region)
    be = _resolve_backend(backend)
    s_dim = dim - 1

    if be == "python":
        rng = random.Random(int(seed))
        pts: list[tuple[float, ...]] = []
        if region == "double_cone":
            half = 0.5 * length
            inv_d = 1.0 / float(dim)
            for _ in range(n_pts):
                u = rng.random()
                if u <= 0.5:
                    t = half * ((2.0 * u) ** inv_d)
                else:
                    t = length - half * ((2.0 * (1.0 - u)) ** inv_d)
                r_max = min(t, length - t)
                x = _sample_unit_ball_stdlib(rng, s_dim, r_max)
                pts.append((t, *x))
        elif region == "box":
            for _ in range(n_pts):
                t = rng.random() * length
                x = tuple(rng.random() * length for _ in range(s_dim))
                pts.append((t, *x))
        elif region == "ball":
            radius = 0.5 * length
            for _ in range(n_pts):
                t = rng.random() * length
                x = _sample_unit_ball_stdlib(rng, s_dim, radius)
                pts.append((t, *x))
        elif region == "slab":
            t_span = aspect * length
            for _ in range(n_pts):
                t = rng.random() * t_span
                x = tuple(rng.random() * length for _ in range(s_dim))
                pts.append((t, *x))
        pts.sort(key=lambda pt: pt[0])
        return pts

    import numpy as np

    rng_np = np.random.default_rng(int(seed))
    coords = np.empty((n_pts, dim), dtype=np.float64)
    if region == "double_cone":
        u = rng_np.random(n_pts)
        half = 0.5 * length
        inv_d = 1.0 / float(dim)
        t = np.where(u <= 0.5, half * np.power(2.0 * u, inv_d), length - half * np.power(2.0 * (1.0 - u), inv_d))
        r_max = np.minimum(t, length - t)
        coords[:, 0] = t
        coords[:, 1:] = _sample_unit_ball_numpy(rng_np, n_pts, s_dim, r_max)
    elif region == "box":
        coords[:, 0] = rng_np.random(n_pts) * length
        coords[:, 1:] = rng_np.random((n_pts, s_dim)) * length
    elif region == "ball":
        coords[:, 0] = rng_np.random(n_pts) * length
        coords[:, 1:] = _sample_unit_ball_numpy(rng_np, n_pts, s_dim, np.full(n_pts, 0.5 * length))
    elif region == "slab":
        coords[:, 0] = rng_np.random(n_pts) * (aspect * length)
        coords[:, 1:] = rng_np.random((n_pts, s_dim)) * length

    order = np.argsort(coords[:, 0], kind="mergesort")
    coords = np.ascontiguousarray(coords[order])
    if be == "numpy":
        return coords
    import torch
    return torch.from_numpy(coords).to(device=_resolve_torch_device())


def _sample_unit_ball_numpy(rng_np: Any, n_pts: int, s_dim: int, radii: Any) -> Any:
    """Vectorized exact uniform sampling in Euclidean ``s_dim``-balls of per-point ``radii``."""
    import numpy as np

    if s_dim <= 0:
        return np.empty((n_pts, 0), dtype=np.float64)
    if s_dim == 1:
        return ((2.0 * rng_np.random(n_pts) - 1.0) * radii)[:, None]
    g = rng_np.standard_normal((n_pts, s_dim))
    norms = np.linalg.norm(g, axis=1)
    bad = norms < 1e-15
    while bool(np.any(bad)):
        nb = int(bad.sum())
        g[bad] = rng_np.standard_normal((nb, s_dim))
        norms = np.linalg.norm(g, axis=1)
        bad = norms < 1e-15
    r = radii * np.power(rng_np.random(n_pts), 1.0 / float(s_dim))
    return g * (r / norms)[:, None]


def sample_desitter_coords(
    n_pts: int,
    dim: int,
    region: str,
    h_tau: float,
    seed: int,
    *,
    aspect: float = DEFAULT_SLAB_ASPECT,
    backend: str = "python",
) -> Any:
    """Sample ``n_pts`` i.i.d. exact ``(-eta)^(-d)`` coordinates in flat-slice ``dS_d``."""
    _validate_spacetime_args(n_pts, dim, region)
    if h_tau < 0.0:
        raise OrderValidationError(f"de Sitter curvature h_tau must be >= 0, got {h_tau}")
    if h_tau == 0.0:
        return sample_flat_coords(n_pts, dim, region, seed, length=1.0, aspect=aspect, backend=backend)

    be = _resolve_backend(backend)
    s_dim = dim - 1
    eta_p = -math.exp(h_tau)
    eta_q = -1.0
    span = eta_q - eta_p

    if be == "python":
        rng = random.Random(int(seed))
        pts: list[tuple[float, ...]] = []
        if region == "double_cone":
            for _ in range(n_pts):
                eta = invert_desitter_nd_time_cdf(rng.random(), dim, eta_p=eta_p, eta_q=eta_q)
                r_max = min(eta - eta_p, eta_q - eta)
                x = _sample_unit_ball_stdlib(rng, s_dim, r_max)
                pts.append((eta, *x))
        elif region == "box":
            for _ in range(n_pts):
                eta = -_sample_power_law_inv_cdf(rng.random(), -eta_q, -eta_p, dim)
                x = tuple(rng.random() * span for _ in range(s_dim))
                pts.append((eta, *x))
        elif region == "ball":
            radius = 0.5 * span
            for _ in range(n_pts):
                eta = -_sample_power_law_inv_cdf(rng.random(), -eta_q, -eta_p, dim)
                x = _sample_unit_ball_stdlib(rng, s_dim, radius)
                pts.append((eta, *x))
        elif region == "slab":
            box_l = span / aspect
            for _ in range(n_pts):
                eta = -_sample_power_law_inv_cdf(rng.random(), -eta_q, -eta_p, dim)
                x = tuple(rng.random() * box_l for _ in range(s_dim))
                pts.append((eta, *x))
        pts.sort(key=lambda pt: pt[0])
        return pts

    import numpy as np

    rng_np = np.random.default_rng(int(seed))
    coords = np.empty((n_pts, dim), dtype=np.float64)
    if region == "double_cone":
        us = rng_np.random(n_pts)
        etas = np.array(
            [invert_desitter_nd_time_cdf(float(u), dim, eta_p=eta_p, eta_q=eta_q) for u in us],
            dtype=np.float64,
        )
        r_max = np.minimum(etas - eta_p, eta_q - etas)
        coords[:, 0] = etas
        coords[:, 1:] = _sample_unit_ball_numpy(rng_np, n_pts, s_dim, r_max)
    else:
        p = float(dim - 1)
        ap = (-eta_q) ** (-p)
        bp = (-eta_p) ** (-p)
        us = rng_np.random(n_pts)
        etas = -np.power(ap * (1.0 - us) + bp * us, -1.0 / p)
        coords[:, 0] = etas
        if region == "box":
            coords[:, 1:] = rng_np.random((n_pts, s_dim)) * span
        elif region == "ball":
            coords[:, 1:] = _sample_unit_ball_numpy(rng_np, n_pts, s_dim, np.full(n_pts, 0.5 * span))
        elif region == "slab":
            coords[:, 1:] = rng_np.random((n_pts, s_dim)) * (span / aspect)

    order = np.argsort(coords[:, 0], kind="mergesort")
    coords = np.ascontiguousarray(coords[order])
    if be == "numpy":
        return coords
    import torch
    return torch.from_numpy(coords).to(device=_resolve_torch_device())


def sample_ads_coords(
    n_pts: int,
    dim: int,
    region: str,
    chi: float,
    seed: int,
    *,
    aspect: float = DEFAULT_SLAB_ASPECT,
    backend: str = "python",
) -> Any:
    """Sample ``n_pts`` i.i.d. exact ``z^(-d)`` coordinates in Poincare-patch ``AdS_d``.

    Coordinates are ordered as ``(t, x_perp_1, ..., x_perp_{d-2}, z)`` with ``z > 0`` strictly
    bounded away from the conformal boundary ``z = 0``. Causal relation is identically
    conformally flat: ``dt > sqrt(sum(dx_perp^2) + dz^2)``.
    """
    _validate_spacetime_args(n_pts, dim, region)
    if chi < 0.0 or chi >= math.pi - 0.1:
        raise OrderValidationError(f"AdS curvature scale chi must lie in [0, pi - 0.1), got {chi}")
    if chi == 0.0:
        return sample_flat_coords(n_pts, dim, region, seed, length=1.0, aspect=aspect, backend=backend)

    be = _resolve_backend(backend)
    k_perp = dim - 2
    z_c = 1.0
    radius = math.sin(0.5 * chi)  # Strictly < 1 so z_min = 1 - radius > 0!

    if region in ("box", "slab"):
        z_min = 1.0
        z_max = math.exp(chi)
        span = z_max - z_min
        t_span = span if region == "box" else aspect * span

        if be == "python":
            rng = random.Random(int(seed))
            pts: list[tuple[float, ...]] = []
            for _ in range(n_pts):
                z = _sample_power_law_inv_cdf(rng.random(), z_min, z_max, dim)
                t = rng.random() * t_span
                x_perp = tuple(rng.random() * span for _ in range(k_perp))
                pts.append((t, *x_perp, z))
            pts.sort(key=lambda pt: pt[0])
            return pts

        import numpy as np

        rng_np = np.random.default_rng(int(seed))
        p = float(dim - 1)
        ap = z_min ** (-p)
        bp = z_max ** (-p)
        us = rng_np.random(n_pts)
        zs = np.power(ap * (1.0 - us) + bp * us, -1.0 / p)
        coords = np.empty((n_pts, dim), dtype=np.float64)
        coords[:, 0] = rng_np.random(n_pts) * t_span
        if k_perp > 0:
            coords[:, 1 : 1 + k_perp] = rng_np.random((n_pts, k_perp)) * span
        coords[:, -1] = zs
        order = np.argsort(coords[:, 0], kind="mergesort")
        coords = np.ascontiguousarray(coords[order])
        if be == "numpy":
            return coords
        import torch
        return torch.from_numpy(coords).to(device=_resolve_torch_device())

    # Exact rejection from piecewise majorizing z^{-d} envelope for double_cone and ball
    bins, cum_w = _build_ads_z_envelope(dim, z_c=z_c, radius=radius, mode=region)
    rng = random.Random(int(seed))
    pts = []
    for _ in range(n_pts):
        while True:
            b_idx = _bisect_cdf(cum_w, rng.random())
            a_b, b_b, g_max = bins[b_idx]
            z = _sample_power_law_inv_cdf(rng.random(), a_b, b_b, dim)
            delta = abs(z - z_c)
            if delta >= radius:
                continue
            if region == "double_cone":
                g_val = _ads_cone_slice_integral(k_perp, delta, radius)
            else:
                g_val = max(0.0, radius * radius - delta * delta) ** (0.5 * k_perp)
            if g_max > 0.0 and rng.random() * g_max <= g_val:
                break

        if region == "ball":
            t = rng.random() * (2.0 * radius)
            rho_max = math.sqrt(max(0.0, radius * radius - delta * delta))
            x_perp = _sample_unit_ball_stdlib(rng, k_perp, rho_max)
            pts.append((t, *x_perp, z))
        else:
            # Sample s in [delta, radius] with density proportional to (s^2 - delta^2)^(k_perp / 2)
            if k_perp == 0:
                s_val = delta + rng.random() * (radius - delta)
            else:
                max_h2 = max(1e-300, radius * radius - delta * delta)
                while True:
                    s_val = delta + rng.random() * (radius - delta)
                    h2 = max(0.0, s_val * s_val - delta * delta)
                    if rng.random() <= (h2 / max_h2) ** (0.5 * k_perp):
                        break
            t = s_val if rng.random() < 0.5 else (2.0 * radius - s_val)
            rho_max = math.sqrt(max(0.0, s_val * s_val - delta * delta))
            x_perp = _sample_unit_ball_stdlib(rng, k_perp, rho_max)
            pts.append((t, *x_perp, z))

    pts.sort(key=lambda pt: pt[0])
    if be == "python":
        return pts
    import numpy as np

    coords = np.asarray(pts, dtype=np.float64)
    if be == "numpy":
        return coords
    import torch
    return torch.from_numpy(coords).to(device=_resolve_torch_device())


# ---------------------------------------------------------------------------
# Conformally Flat Lightcone Relation (Exact Dual Python / NumPy / Torch)
# ---------------------------------------------------------------------------
def coords_to_causal_adj(
    coords: Any,
    *,
    backend: str = "python",
    eps_margin: float = 0.0,
) -> tuple[tuple[int, ...] | None, Any]:
    """Compute exact conformally flat causal relation ``dt > 0 and dt^2 > ||dx||^2``.

    Returns ``(future_masks_or_None, adj_matrix)`` in the requested backend.
    """
    be = _resolve_backend(backend)
    if be == "python":
        pts = [tuple(float(v) for v in row) for row in coords]
        n = len(pts)
        d = len(pts[0]) if n > 0 else 0
        masks = [0] * n
        for i in range(n):
            pi = pts[i]
            ti = pi[0]
            m = 0
            for j in range(n):
                if i == j:
                    continue
                pj = pts[j]
                dt = pj[0] - ti
                if dt > 0.0:
                    dist2 = 0.0
                    for k in range(1, d):
                        dk = pj[k] - pi[k]
                        dist2 += dk * dk
                    if eps_margin > 0.0:
                        if dt > math.sqrt(dist2) + eps_margin:
                            m |= 1 << j
                    elif dt * dt > dist2:
                        m |= 1 << j
            masks[i] = m
        return tuple(masks), None

    if be == "numpy":
        import numpy as np

        arr = np.asarray(coords, dtype=np.float64)
        n = int(arr.shape[0])
        t64 = arr[:, 0]
        t32 = t64.astype(np.float32)
        dt32 = t32[None, :] - t32[:, None]
        x32 = arr[:, 1:].astype(np.float32)
        dist2_32 = np.zeros((n, n), dtype=np.float32)
        for k in range(x32.shape[1]):
            dk = x32[None, :, k] - x32[:, None, k]
            dist2_32 += dk * dk
        if eps_margin > 0.0:
            dist32 = np.sqrt(dist2_32)
            adj = ((dt32 > 0.0) & (dt32 > dist32 + eps_margin)).astype(np.uint8)
            ambig = (dt32 > -1e-5) & (
                np.abs(dt32 - (dist32 + eps_margin)) <= 2e-5 * (np.abs(dt32) + dist32 + eps_margin + 1e-6)
            )
            np.fill_diagonal(ambig, False)
            if bool(np.any(ambig)):
                ii, jj = np.nonzero(ambig)
                dt_ex = t64[jj] - t64[ii]
                dx_ex = arr[jj, 1:] - arr[ii, 1:]
                d2_ex = np.sum(dx_ex * dx_ex, axis=1)
                adj[ii, jj] = ((dt_ex > 0.0) & (dt_ex > np.sqrt(d2_ex) + eps_margin)).astype(np.uint8)
        else:
            dt2_32 = dt32 * dt32
            adj = ((dt32 > 0.0) & (dt2_32 > dist2_32)).astype(np.uint8)
            ambig = (dt32 > -1e-5) & (
                (np.abs(dt32) <= 1e-5) | (np.abs(dt2_32 - dist2_32) <= 2e-5 * (dt2_32 + dist2_32 + 1e-6))
            )
            np.fill_diagonal(ambig, False)
            if bool(np.any(ambig)):
                ii, jj = np.nonzero(ambig)
                dt_ex = t64[jj] - t64[ii]
                dx_ex = arr[jj, 1:] - arr[ii, 1:]
                d2_ex = np.sum(dx_ex * dx_ex, axis=1)
                adj[ii, jj] = ((dt_ex > 0.0) & (dt_ex * dt_ex > d2_ex)).astype(np.uint8)
        np.fill_diagonal(adj, 0)
        return None, adj

    import torch

    dev = _resolve_torch_device()
    ten = coords if _is_torch_tensor(coords) else torch.as_tensor(coords, dtype=torch.float64, device=dev)
    ten = ten.to(device=dev, dtype=torch.float64)
    t = ten[:, 0]
    dt = t.unsqueeze(0) - t.unsqueeze(1)
    x = ten[:, 1:]
    diff = x.unsqueeze(0) - x.unsqueeze(1)
    dist2 = (diff * diff).sum(dim=2)
    if eps_margin > 0.0:
        adj = ((dt > 0.0) & (dt > torch.sqrt(dist2) + eps_margin)).to(torch.uint8)
    else:
        adj = ((dt > 0.0) & (dt * dt > dist2)).to(torch.uint8)
    adj.fill_diagonal_(0)
    return None, adj


def _finalize_sample(
    n_pts: int,
    future_masks: tuple[int, ...] | None,
    adj: Any,
    *,
    backend: str,
    label: int,
    family: str,
    dim: int | None,
    curvature: float | None,
    region: str | None,
    params: dict[str, Any],
    seed: int,
    verify_poset: bool = True,
) -> CausalOrderSample:
    assert_valid_family_label(family, label)
    target_rep = adj if adj is not None else future_masks
    if verify_poset:
        assert_valid_strict_poset(target_rep)
    inv = compute_order_invariants(target_rep)
    return CausalOrderSample(
        n_elements=n_pts,
        future_masks=future_masks,
        adj=adj,
        backend=backend,
        label=label,
        family=family,
        dim=dim,
        curvature=curvature,
        region=region,
        params=dict(params),
        seed=int(seed),
        f2=float(inv["f2"]),
        f3=float(inv["f3"]),
        is_shuffled=False,
    )


# ---------------------------------------------------------------------------
# Spacetime World Generator (Label = 1)
# ---------------------------------------------------------------------------
def generate_spacetime_order(
    family: str,
    n_pts: int,
    dim: int,
    region: str,
    seed: int,
    *,
    curvature: float = 0.0,
    matched_flat_to_ds_h_tau: float | None = None,
    aspect: float = DEFAULT_SLAB_ASPECT,
    backend: str = "python",
    verify_poset: bool = True,
) -> CausalOrderSample:
    """Generate a single spacetime causal order (``flat``, ``ds``, or ``ads``; ``label = 1``)."""
    fam = str(family).strip().lower()
    if fam not in SPACETIME_FAMILIES:
        raise OrderValidationError(f"Unknown spacetime family {family!r}; expected one of {sorted(SPACETIME_FAMILIES)}")
    _validate_spacetime_args(n_pts, dim, region)
    be = _resolve_backend(backend)

    params: dict[str, Any] = {"region": region, "dim": dim, "aspect": aspect}
    if fam == "flat":
        if curvature != 0.0:
            raise OrderValidationError(f"Flat Minkowski must have curvature=0.0, got {curvature}")
        length = 1.0
        if matched_flat_to_ds_h_tau is not None:
            if region != "double_cone":
                raise OrderValidationError("matched_flat_to_ds_h_tau applies only to region='double_cone'")
            length = matched_flat_diamond_length_nd(dim, matched_flat_to_ds_h_tau, H=1.0)
            params["matched_flat_to_ds_h_tau"] = float(matched_flat_to_ds_h_tau)
            params["length_flat"] = float(length)
        coords = sample_flat_coords(n_pts, dim, region, seed, length=length, aspect=aspect, backend=be)
        curv_val = 0.0
    elif fam == "ds":
        h_tau = float(curvature) if curvature > 0.0 else 1.0
        params["h_tau"] = h_tau
        coords = sample_desitter_coords(n_pts, dim, region, h_tau, seed, aspect=aspect, backend=be)
        curv_val = h_tau
    else:  # ads
        chi = float(curvature) if curvature > 0.0 else 1.0
        params["chi_ads"] = chi
        coords = sample_ads_coords(n_pts, dim, region, chi, seed, aspect=aspect, backend=be)
        curv_val = -chi

    masks, adj = coords_to_causal_adj(coords, backend=be)
    return _finalize_sample(
        n_pts,
        masks,
        adj,
        backend=be,
        label=1,
        family=fam,
        dim=dim,
        curvature=curv_val,
        region=region,
        params=params,
        seed=seed,
        verify_poset=verify_poset,
    )


# ---------------------------------------------------------------------------
# Non-Spacetime Family 1: Generalized Kleitman-Rothschild Layered Orders (k = 2..5)
# ---------------------------------------------------------------------------
def _layered_partition_sizes(n_pts: int, k_layers: int) -> tuple[int, ...]:
    """Canonical generalized KR layer sizes summing strictly to ``n_pts``."""
    if k_layers not in LAYERED_K_VALUES:
        raise OrderValidationError(f"k_layers must be in {LAYERED_K_VALUES}, got {k_layers}")
    if n_pts < k_layers:
        raise OrderValidationError(f"n_pts={n_pts} must be >= k_layers={k_layers}")
    weight_map: dict[int, tuple[float, ...]] = {
        2: (0.5, 0.5),
        3: (0.25, 0.5, 0.25),
        4: (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
        5: (0.125, 0.25, 0.25, 0.25, 0.125),
    }
    weights = weight_map[k_layers]
    raw = [max(1, int(round(w * n_pts))) for w in weights]
    diff = n_pts - sum(raw)
    mid = k_layers // 2
    raw[mid] += diff
    if any(s <= 0 for s in raw):
        base, rem = divmod(n_pts, k_layers)
        raw = [base + (1 if i < rem else 0) for i in range(k_layers)]
    return tuple(raw)


def _binomial_pmf_trimmed(n: int, p: float, eps: float = 1e-12) -> list[tuple[int, float]]:
    """Exact Binomial(n, p) PMF trimmed to entries > eps (pure stdlib, stable in log-space)."""
    if p <= 0.0:
        return [(0, 1.0)]
    if p >= 1.0:
        return [(n, 1.0)]
    mode = int(round(n * p))
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)

    def pmf(k: int) -> float:
        return math.exp(lg_n1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q)

    out: list[tuple[int, float]] = [(mode, pmf(mode))]
    for k in range(mode - 1, -1, -1):
        val = pmf(k)
        if val < eps:
            break
        out.append((k, val))
    for k in range(mode + 1, n + 1):
        val = pmf(k)
        if val < eps:
            break
        out.append((k, val))
    return out


def layered_expected_f2(n_pts: int, k_layers: int, edge_prob: float) -> float:
    """Exact expected ``f2`` of a ``k``-layered adjacent-Bernoulli(p) transitively closed poset."""
    if edge_prob <= 0.0:
        return 0.0
    sizes = _layered_partition_sizes(n_pts, k_layers)
    if edge_prob >= 1.0:
        pairs = sum(sizes[a] * sizes[b] for a in range(k_layers) for b in range(a + 1, k_layers))
        return (2.0 * pairs) / float(n_pts * (n_pts - 1))

    q = 1.0 - edge_prob
    expected_pairs = 0.0
    for a in range(k_layers - 1):
        # Exact Markov chain of reach-count distribution R_1 -> R_2 -> ...
        dist: dict[int, float] = {k: pr for k, pr in _binomial_pmf_trimmed(sizes[a + 1], edge_prob)}
        expected_pairs += sizes[a] * sizes[a + 1] * edge_prob
        for b in range(a + 2, k_layers):
            # Probability a vertex in layer b is reached from fixed u in layer a
            prob_reach_b = 0.0
            for r_prev, pr in dist.items():
                if r_prev > 0:
                    prob_reach_b += pr * (1.0 - (q ** r_prev))
            expected_pairs += sizes[a] * sizes[b] * prob_reach_b
            if b + 1 < k_layers:
                # Propagate exact reach-count distribution into layer b
                nxt_dist: dict[int, float] = {}
                for r_prev, pr in dist.items():
                    if pr < 1e-12:
                        continue
                    pb = 1.0 - (q ** r_prev) if r_prev > 0 else 0.0
                    for r_cur, pr_cur in _binomial_pmf_trimmed(sizes[b], pb):
                        w = pr * pr_cur
                        if w >= 1e-12:
                            nxt_dist[r_cur] = nxt_dist.get(r_cur, 0.0) + w
                dist = nxt_dist
    return (2.0 * expected_pairs) / float(n_pts * (n_pts - 1))


def _build_monotone_curve(
    eval_fn: Any,
    x_grid: Sequence[float],
    *,
    max_gap: float = 0.02,
    max_knots: int = 64,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Build an adaptively refined monotone table ``(xs, ys)`` covering ``eval_fn`` smoothly."""
    pts: list[tuple[float, float]] = [(float(x), float(eval_fn(float(x)))) for x in x_grid]
    pts.sort(key=lambda item: item[0])
    while len(pts) < max_knots:
        best_idx = -1
        best_gap = max_gap
        for i in range(len(pts) - 1):
            gap = pts[i + 1][1] - pts[i][1]
            if gap > best_gap and (pts[i + 1][0] - pts[i][0]) > 1e-9:
                best_gap = gap
                best_idx = i
        if best_idx < 0:
            break
        x0, x1 = pts[best_idx][0], pts[best_idx + 1][0]
        if x0 > 1e-7 and (x1 / x0) > 4.0:
            xm = math.sqrt(x0 * x1)
        else:
            xm = 0.5 * (x0 + x1)
        pts.insert(best_idx + 1, (xm, float(eval_fn(xm))))
    return tuple(p[0] for p in pts), tuple(p[1] for p in pts)


def _invert_monotone_curve(
    xs: Sequence[float],
    ys: Sequence[float],
    target_y: float,
) -> tuple[float, float, float, float, float]:
    """Binary search + monotone linear interpolation returning ``(x_interp, x_lo, x_hi, y_lo, y_hi)``."""
    lo, hi = 0, len(ys) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if ys[mid] < target_y:
            lo = mid
        else:
            hi = mid
    x0, x1 = float(xs[lo]), float(xs[hi])
    y0, y1 = float(ys[lo]), float(ys[hi])
    if y1 <= y0 + 1e-15:
        return 0.5 * (x0 + x1), x0, x1, y0, y1
    frac = max(0.0, min(1.0, (target_y - y0) / (y1 - y0)))
    return x0 + frac * (x1 - x0), x0, x1, y0, y1


@lru_cache(maxsize=64)
def _layered_f2_curve(n_pts: int, k_layers: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Pre-tabulated adaptive monotone ``p -> E[f2]`` curve for ``k >= 4`` layered posets."""
    scale = 1.0 / math.sqrt(float(max(n_pts, 4)))
    raw_grid = sorted(
        {
            0.0,
            min(1.0, 0.05 * scale),
            min(1.0, 0.15 * scale),
            min(1.0, 0.3 * scale),
            min(1.0, 0.5 * scale),
            min(1.0, 0.8 * scale),
            min(1.0, 1.2 * scale),
            min(1.0, 1.8 * scale),
            min(1.0, 2.6 * scale),
            min(1.0, 4.0 * scale),
            min(1.0, 6.0 * scale),
            0.25,
            0.50,
            0.75,
            1.0,
        }
    )
    return _build_monotone_curve(
        lambda p: layered_expected_f2(n_pts, k_layers, p),
        raw_grid,
        max_gap=0.02,
        max_knots=56,
    )


@lru_cache(maxsize=2048)
def calibrate_layered_edge_prob(n_pts: int, k_layers: int, target_f2_rounded: float) -> float:
    """Calibrate adjacent-layer edge probability ``p*`` matching ``target_f2`` (Trap 1)."""
    target_f2 = float(target_f2_rounded)
    if not (0.0 < target_f2 < 1.0):
        raise OrderValidationError(f"target_f2 must lie in (0, 1), got {target_f2}")
    f2_max = layered_expected_f2(n_pts, k_layers, 1.0)
    if target_f2 > f2_max + 1e-9:
        raise OrderValidationError(
            f"Trap 1 impossible target: {k_layers}-layer poset of size {n_pts} has max f2={f2_max:.5f} < {target_f2:.5f}"
        )
    if k_layers == 2:
        sizes = _layered_partition_sizes(n_pts, 2)
        return min(1.0, (target_f2 * n_pts * (n_pts - 1)) / (2.0 * sizes[0] * sizes[1]))
    if k_layers == 3:
        # Exact O(1) closed-form scalar bisection for 3 layers
        sizes = _layered_partition_sizes(n_pts, 3)
        n0, n1, n2 = sizes
        denom = float(n_pts * (n_pts - 1))
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            p02 = 1.0 - ((1.0 - mid * mid) ** n1)
            f2_m = (2.0 * (mid * (n0 * n1 + n1 * n2) + p02 * n0 * n2)) / denom
            if f2_m < target_f2:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    xs, ys = _layered_f2_curve(n_pts, k_layers)
    p_est, x0, x1, y0, y1 = _invert_monotone_curve(xs, ys, target_f2)
    if (y1 - y0) <= 0.01:
        return p_est
    # 2-step secant/bisection refinement on narrow bracket
    lo, hi = x0, x1
    f_lo, f_hi = y0, y1
    p_cur = p_est
    for _ in range(2):
        f_cur = layered_expected_f2(n_pts, k_layers, p_cur)
        if abs(f_cur - target_f2) <= 1e-4:
            return p_cur
        if f_cur < target_f2:
            lo, f_lo = p_cur, f_cur
        else:
            hi, f_hi = p_cur, f_cur
        if f_hi > f_lo + 1e-12:
            frac = max(0.2, min(0.8, (target_f2 - f_lo) / (f_hi - f_lo)))
            p_cur = lo + frac * (hi - lo)
        else:
            p_cur = 0.5 * (lo + hi)
    return p_cur


def generate_layered_order(
    n_pts: int,
    k_layers: int,
    seed: int,
    *,
    edge_prob: float | None = None,
    matched: bool = False,
    target_f2: float | None = None,
    backend: str = "python",
    verify_poset: bool = True,
) -> CausalOrderSample:
    """Generate a generalized Kleitman-Rothschild ``k``-layered strict partial order (label = 0)."""
    if k_layers not in LAYERED_K_VALUES:
        raise OrderValidationError(f"k_layers must be in {LAYERED_K_VALUES}, got {k_layers}")
    if matched:
        if target_f2 is None:
            raise OrderValidationError("matched=True requires target_f2 for layered orders")
        p = calibrate_layered_edge_prob(n_pts, k_layers, round(float(target_f2), 6))
    else:
        p = 0.5 if edge_prob is None else float(edge_prob)
        if not (0.0 <= p <= 1.0):
            raise OrderValidationError(f"edge_prob must lie in [0, 1], got {p}")

    be = _resolve_backend(backend)
    sizes = _layered_partition_sizes(n_pts, k_layers)
    offsets = [0]
    for sz in sizes:
        offsets.append(offsets[-1] + sz)

    if be == "python":
        rng = random.Random(int(seed))
        raw_masks = [0] * n_pts
        for layer in range(k_layers - 1):
            a0, a1 = offsets[layer], offsets[layer + 1]
            b0, b1 = offsets[layer + 1], offsets[layer + 2]
            for u in range(a0, a1):
                m = 0
                for v in range(b0, b1):
                    if rng.random() < p:
                        m |= 1 << v
                raw_masks[u] = m
        masks = transitive_closure_dag_bitsets(raw_masks)
        adj = None
    elif be == "numpy":
        import numpy as np

        rng_np = np.random.default_rng(int(seed))
        adj_b = np.zeros((n_pts, n_pts), dtype=np.bool_)
        blocks: list[Any] = []
        for layer in range(k_layers - 1):
            a0, a1 = offsets[layer], offsets[layer + 1]
            b0, b1 = offsets[layer + 1], offsets[layer + 2]
            blk = rng_np.random((a1 - a0, b1 - b0)) < p
            adj_b[a0:a1, b0:b1] = blk
            blocks.append(blk)
        # Fast exact multi-layer block transitive closure (at most 6 tiny block products for k<=5)
        for a in range(k_layers - 2):
            a0, a1 = offsets[a], offsets[a + 1]
            cur = blocks[a]
            for b in range(a + 2, k_layers):
                b0, b1 = offsets[b], offsets[b + 1]
                cur = (cur.astype(np.float32) @ blocks[b - 1].astype(np.float32)) > 0.5
                adj_b[a0:a1, b0:b1] = cur
        adj = adj_b.astype(np.uint8)
        masks = None
    else:
        import torch

        dev = _resolve_torch_device()
        gen = torch.Generator(device="cpu").manual_seed(int(seed) & ((1 << 63) - 1))
        adj_b = torch.zeros((n_pts, n_pts), dtype=torch.bool, device=dev)
        blocks_t: list[Any] = []
        for layer in range(k_layers - 1):
            a0, a1 = offsets[layer], offsets[layer + 1]
            b0, b1 = offsets[layer + 1], offsets[layer + 2]
            blk = (torch.rand((a1 - a0, b1 - b0), generator=gen) < p).to(device=dev)
            adj_b[a0:a1, b0:b1] = blk
            blocks_t.append(blk)
        for a in range(k_layers - 2):
            a0, a1 = offsets[a], offsets[a + 1]
            cur = blocks_t[a]
            for b in range(a + 2, k_layers):
                b0, b1 = offsets[b], offsets[b + 1]
                cur = (cur.to(torch.float32) @ blocks_t[b - 1].to(torch.float32)) > 0.5
                adj_b[a0:a1, b0:b1] = cur
        adj = adj_b.to(torch.uint8)
        masks = None

    return _finalize_sample(
        n_pts,
        masks,
        adj,
        backend=be,
        label=0,
        family="layered",
        dim=None,
        curvature=None,
        region=None,
        params={
            "k_layers": k_layers,
            "layer_sizes": list(sizes),
            "edge_prob": p,
            "matched": bool(matched),
            "target_f2": target_f2,
        },
        seed=seed,
        verify_poset=verify_poset,
    )


# ---------------------------------------------------------------------------
# Non-Spacetime Family 2: Grown Orders (Transitive Percolation)
# ---------------------------------------------------------------------------
def transitive_percolation_expected_f2(n_pts: int, edge_prob: float) -> float:
    """Exact expected ``f2`` of transitive percolation on ``n_pts`` elements (pure stdlib DP)."""
    if edge_prob <= 0.0:
        return 0.0
    if edge_prob >= 1.0:
        return 1.0
    q = 1.0 - edge_prob
    # Exact pure-birth Markov chain for S_L = |{i..i+L-1} reachable from i|
    probs = [1.0]
    s_lo = 1
    total_out = 0.0
    q_pow_cache: dict[int, float] = {}
    for _step in range(2, n_pts + 1):
        m = len(probs)
        nxt = [0.0] * (m + 1)
        for idx, pr in enumerate(probs):
            if pr < 1e-14:
                continue
            s = s_lo + idx
            qs = q_pow_cache.get(s)
            if qs is None:
                qs = q ** s
                q_pow_cache[s] = qs
            nxt[idx] += pr * qs
            nxt[idx + 1] += pr * (1.0 - qs)
        lo_i = 0
        hi_i = len(nxt) - 1
        while lo_i <= hi_i and nxt[lo_i] < 1e-14:
            lo_i += 1
        while hi_i >= lo_i and nxt[hi_i] < 1e-14:
            hi_i -= 1
        s_lo += lo_i
        probs = nxt[lo_i : hi_i + 1]
        mean_s = 0.0
        for idx, pr in enumerate(probs):
            mean_s += pr * float(s_lo + idx)
        total_out += mean_s - 1.0
    return (2.0 * total_out) / float(n_pts * (n_pts - 1))


def _transitive_percolation_expected_f2_fast(n_pts: int, edge_prob: float) -> float:
    """Vectorized NumPy pure-birth DP for ``E[f2(N, p)]`` (falls back to pure stdlib)."""
    if not _has_numpy():
        return transitive_percolation_expected_f2(n_pts, edge_prob)
    if edge_prob <= 0.0:
        return 0.0
    if edge_prob >= 1.0:
        return 1.0
    import numpy as np

    q = 1.0 - edge_prob
    q_pows = np.power(q, np.arange(n_pts + 2, dtype=np.float64))
    probs = np.array([1.0], dtype=np.float64)
    s_lo = 1
    total_out = 0.0
    for _step in range(2, n_pts + 1):
        m = probs.size
        qs = q_pows[s_lo : s_lo + m]
        nxt = np.zeros(m + 1, dtype=np.float64)
        nxt[:-1] += probs * qs
        nxt[1:] += probs * (1.0 - qs)
        nz = np.flatnonzero(nxt > 1e-14)
        if nz.size == 0:
            break
        lo_i = int(nz[0])
        hi_i = int(nz[-1])
        s_lo += lo_i
        probs = nxt[lo_i : hi_i + 1]
        s_vals = np.arange(s_lo, s_lo + probs.size, dtype=np.float64)
        total_out += float(np.dot(probs, s_vals)) - 1.0
    return (2.0 * total_out) / float(n_pts * (n_pts - 1))


@lru_cache(maxsize=64)
def _percolation_f2_curve(n_pts: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Pre-tabulated adaptive monotone ``p -> E[f2]`` curve cached once per ``n_pts``."""
    inv_n = 1.0 / float(max(n_pts, 2))
    log_n = math.log(float(max(n_pts, 3)))
    raw_grid = sorted(
        {
            0.0,
            min(1.0, 0.05 * inv_n),
            min(1.0, 0.25 * inv_n),
            min(1.0, 0.6 * inv_n),
            min(1.0, 1.0 * inv_n),
            min(1.0, 1.6 * inv_n),
            min(1.0, 2.5 * inv_n),
            min(1.0, 0.7 * log_n * inv_n),
            min(1.0, 1.0 * log_n * inv_n),
            min(1.0, 1.4 * log_n * inv_n),
            min(1.0, 2.0 * log_n * inv_n),
            min(1.0, 3.0 * log_n * inv_n),
            min(1.0, 5.0 * log_n * inv_n),
            min(1.0, 10.0 * log_n * inv_n),
            0.25,
            0.50,
            1.0,
        }
    )
    return _build_monotone_curve(
        lambda p: _transitive_percolation_expected_f2_fast(n_pts, p),
        raw_grid,
        max_gap=0.02,
        max_knots=64,
    )


@lru_cache(maxsize=2048)
def calibrate_percolation_prob(n_pts: int, target_f2_rounded: float) -> float:
    """Calibrate transitive-percolation raw link probability ``p*`` matching ``target_f2``."""
    target_f2 = float(target_f2_rounded)
    if not (0.0 < target_f2 < 1.0):
        raise OrderValidationError(f"target_f2 must lie in (0, 1), got {target_f2}")
    xs, ys = _percolation_f2_curve(n_pts)
    p_est, x0, x1, y0, y1 = _invert_monotone_curve(xs, ys, target_f2)
    if (y1 - y0) <= 0.01:
        return p_est
    lo, hi = x0, x1
    f_lo, f_hi = y0, y1
    p_cur = p_est
    for _ in range(2):
        f_cur = _transitive_percolation_expected_f2_fast(n_pts, p_cur)
        if abs(f_cur - target_f2) <= 2e-4:
            return p_cur
        if f_cur < target_f2:
            lo, f_lo = p_cur, f_cur
        else:
            hi, f_hi = p_cur, f_cur
        if f_hi > f_lo + 1e-12:
            frac = max(0.2, min(0.8, (target_f2 - f_lo) / (f_hi - f_lo)))
            p_cur = lo + frac * (hi - lo)
        else:
            p_cur = 0.5 * (lo + hi)
    return p_cur


def generate_transitive_percolation_order(
    n_pts: int,
    seed: int,
    *,
    edge_prob: float | None = None,
    matched: bool = False,
    target_f2: float | None = None,
    backend: str = "python",
    verify_poset: bool = True,
) -> CausalOrderSample:
    """Generate a sequential grown order via transitive percolation (label = 0)."""
    if n_pts < 2:
        raise OrderValidationError(f"n_pts must be >= 2, got {n_pts}")
    if matched:
        if target_f2 is None:
            raise OrderValidationError("matched=True requires target_f2 for transitive_percolation")
        p = calibrate_percolation_prob(n_pts, round(float(target_f2), 6))
    else:
        p = (3.0 / float(n_pts)) if edge_prob is None else float(edge_prob)
        if not (0.0 <= p <= 1.0):
            raise OrderValidationError(f"edge_prob must lie in [0, 1], got {p}")

    be = _resolve_backend(backend)
    if be == "python":
        rng = random.Random(int(seed))
        raw_masks = [0] * n_pts
        for i in range(n_pts - 1):
            m = 0
            for j in range(i + 1, n_pts):
                if rng.random() < p:
                    m |= 1 << j
            raw_masks[i] = m
        masks = transitive_closure_dag_bitsets(raw_masks)
        adj = None
    elif be == "numpy":
        import numpy as np

        rng_np = np.random.default_rng(int(seed))
        raw = np.triu(rng_np.random((n_pts, n_pts)) < p, k=1)
        adj = transitive_closure_dag_numpy(raw)
        masks = None
    else:
        import torch

        dev = _resolve_torch_device()
        gen = torch.Generator(device="cpu").manual_seed(int(seed) & ((1 << 63) - 1))
        raw = torch.triu(torch.rand((n_pts, n_pts), generator=gen) < p, diagonal=1).to(device=dev)
        adj = transitive_closure_dag_torch(raw)
        masks = None

    return _finalize_sample(
        n_pts,
        masks,
        adj,
        backend=be,
        label=0,
        family="transitive_percolation",
        dim=None,
        curvature=None,
        region=None,
        params={"edge_prob": p, "matched": bool(matched), "target_f2": target_f2},
        seed=seed,
        verify_poset=verify_poset,
    )


# ---------------------------------------------------------------------------
# Non-Spacetime Family 3: Perturbed & Transitively Re-Closed Sprinklings
# ---------------------------------------------------------------------------
def _apply_perturbation_and_reclose_bitsets(
    base_links: Sequence[int],
    n_pts: int,
    q_del: float,
    q_add: float,
    rng: random.Random,
) -> tuple[int, ...]:
    """Delete fraction ``q_del`` of Hasse links, add fraction ``q_add`` acyclic shortcuts, re-close."""
    raw = [0] * n_pts
    for i in range(n_pts - 1):
        m = 0
        # Keep each Hasse link with probability 1 - q_del
        rem = int(base_links[i])
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            rem ^= lsb
            if rng.random() >= q_del:
                m |= lsb
        # Add acyclic shortcut pairs i < j with probability q_add
        if q_add > 0.0:
            # Geometric skip sampling makes sparse q_add O(q_add * N^2) instead of O(N^2)
            if q_add < 0.05:
                log1mq = math.log1p(-q_add)
                j = i + 1
                while j < n_pts:
                    u = max(1e-16, rng.random())
                    step = int(math.log(u) / log1mq)
                    j += step
                    if j < n_pts:
                        m |= 1 << j
                    j += 1
            else:
                for j in range(i + 1, n_pts):
                    if rng.random() < q_add:
                        m |= 1 << j
        raw[i] = m
    return transitive_closure_dag_bitsets(raw)


def _apply_perturbation_and_reclose_numpy(
    base_links: Any,
    q_del: float,
    q_add: float,
    rng_np: Any,
) -> Any:
    import numpy as np

    n = int(base_links.shape[0])
    b_links = base_links.astype(np.bool_, copy=False)
    rows, cols = np.nonzero(b_links)
    keep = rng_np.random(rows.size, dtype=np.float32) >= np.float32(q_del)
    if q_add > 0.0:
        if q_add < 0.03:
            # Sparse shortcut sampling via exact Binomial(N*(N-1)/2, q_add) + upper-tri rejection
            raw_masks = [0] * n
            for r, c in zip(rows[keep].tolist(), cols[keep].tolist()):
                raw_masks[r] |= 1 << c
            n_pairs = (n * (n - 1)) // 2
            k_add = int(rng_np.binomial(n_pairs, q_add))
            if k_add > 0:
                # Sample k_add distinct upper-tri pairs via fast flat index sampling
                if k_add * 4 < n_pairs:
                    seen: set[int] = set()
                    while len(seen) < k_add:
                        need = max(16, int((k_add - len(seen)) * 1.25))
                        u_i = rng_np.integers(0, n, size=need)
                        u_j = rng_np.integers(0, n, size=need)
                        diff_m = u_i != u_j
                        u_i = u_i[diff_m]
                        u_j = u_j[diff_m]
                        lo_ij = np.minimum(u_i, u_j).tolist()
                        hi_ij = np.maximum(u_i, u_j).tolist()
                        for a, b_idx in zip(lo_ij, hi_ij):
                            key_p = a * n + b_idx
                            if key_p not in seen:
                                seen.add(key_p)
                                raw_masks[a] |= 1 << b_idx
                                if len(seen) >= k_add:
                                    break
                else:
                    adds = np.triu(rng_np.random((n, n), dtype=np.float32) < np.float32(q_add), k=1)
                    adds[rows[keep], cols[keep]] = True
                    return transitive_closure_dag_numpy(adds)
            closed = transitive_closure_dag_bitsets(raw_masks)
            return bitsets_to_numpy(closed)
        raw = np.triu(rng_np.random((n, n), dtype=np.float32) < np.float32(q_add), k=1)
        if bool(np.any(keep)):
            raw[rows[keep], cols[keep]] = True
        return transitive_closure_dag_numpy(raw)
    raw_masks = [0] * n
    for r, c in zip(rows[keep].tolist(), cols[keep].tolist()):
        raw_masks[r] |= 1 << c
    closed = transitive_closure_dag_bitsets(raw_masks)
    return bitsets_to_numpy(closed)


def _apply_perturbation_and_reclose_torch(
    base_links: Any,
    q_del: float,
    q_add: float,
    seed: int,
) -> Any:
    import torch

    n = int(base_links.shape[0])
    dev = base_links.device
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & ((1 << 63) - 1))
    keep = base_links.to(torch.bool) & (torch.rand((n, n), generator=gen).to(device=dev) >= q_del)
    if q_add > 0.0:
        adds = torch.triu(torch.rand((n, n), generator=gen) < q_add, diagonal=1).to(device=dev)
        raw = keep | adds
    else:
        raw = keep
    return transitive_closure_dag_torch(raw)


_PERTURBED_U_ADD_CACHE: OrderedDict[int, dict[str, Any]] = OrderedDict()
_PERTURBED_BASE_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_PERTURBED_CURVE_CACHE: dict[tuple[Any, ...], list[tuple[float, float]]] = {}


def clear_order_calibration_caches() -> None:
    """Clear all ORDER-1a calibration caches (curves, base links, and LRU tables)."""
    _PERTURBED_U_ADD_CACHE.clear()
    _PERTURBED_BASE_CACHE.clear()
    _PERTURBED_CURVE_CACHE.clear()
    calibrate_perturbed_params.cache_clear()
    calibrate_layered_edge_prob.cache_clear()
    _layered_f2_curve.cache_clear()
    calibrate_percolation_prob.cache_clear()
    _percolation_f2_curve.cache_clear()
    calibrate_lattice_alpha.cache_clear()
    _lattice_ratio_quantiles.cache_clear()


def _get_shared_u_add_cal(n_pts: int, n_cal: int) -> dict[str, Any]:
    """Build or fetch shared CRN upper-triangular shortcut thresholds once per ``n_pts``.

    Shared strictly across calibration runs (never training samples) to keep RAM bounded
    (~24 MB at N=1024 across all 32 base geometries) and accelerate sparse ``qa < 0.15`` lookups
    via pre-sorted ``searchsorted`` arrays.
    """
    cached = _PERTURBED_U_ADD_CACHE.get(n_pts)
    if cached is not None and cached["n_cal"] >= n_cal:
        _PERTURBED_U_ADD_CACHE.move_to_end(n_pts)
        return cached
    import numpy as np

    tril_mask = np.tril(np.ones((n_pts, n_pts), dtype=np.bool_), k=0)
    sparse_cutoff = np.float32(0.15)
    dense_list: list[Any] = []
    sparse_list: list[tuple[Any, Any, Any]] = []
    for c_idx in range(n_cal):
        p_seed = derive_world_seed("perturbed_cal_uadd", n_pts, "cal", c_idx)
        rng_c = np.random.default_rng(p_seed)
        u_add = rng_c.random((n_pts, n_pts), dtype=np.float32)
        u_add[tril_mask] = np.float32(2.0)
        dense_list.append(u_add)
        sr, sc = np.nonzero(u_add < sparse_cutoff)
        sv = u_add[sr, sc]
        order = np.argsort(sv)
        sparse_list.append((sv[order], sr[order].astype(np.int32), sc[order].astype(np.int32)))
    entry = {
        "n_cal": n_cal,
        "sparse_cutoff": float(sparse_cutoff),
        "dense": dense_list,
        "sparse": sparse_list,
    }
    while len(_PERTURBED_U_ADD_CACHE) >= 6:
        _PERTURBED_U_ADD_CACHE.popitem(last=False)
    _PERTURBED_U_ADD_CACHE[n_pts] = entry
    return entry


def _perturbed_n_cal_for_n(n_pts: int) -> int:
    """Scale-aware calibration draw count keeping calibration SE <= 0.0025 at N >= 1024."""
    if n_pts <= 256:
        return 16
    if n_pts <= 512:
        return 12
    if n_pts <= 1024:
        return 6
    return 4


def _get_perturbed_cal_bases(
    n_pts: int,
    base_family: str,
    dim: int,
    region: str,
    curvature_2dp: float,
) -> dict[str, Any]:
    """Build or fetch LRU-cached CRN base Hasse links & shortcut thresholds for perturbed calibration."""
    cal_backend = "numpy" if _has_numpy() else "python"
    key = (n_pts, base_family, dim, region, curvature_2dp, cal_backend)
    cached = _PERTURBED_BASE_CACHE.get(key)
    if cached is not None:
        _PERTURBED_BASE_CACHE.move_to_end(key)
        return cached

    n_cal = _perturbed_n_cal_for_n(n_pts)
    entry: dict[str, Any] = {"backend": cal_backend, "n_cal": n_cal, "n_pts": n_pts}
    if cal_backend == "python":
        links_list: list[tuple[int, ...]] = []
        for c_idx in range(n_cal):
            s_seed = derive_world_seed(
                "perturbed_cal_base",
                n_pts,
                "cal",
                c_idx,
                dim=dim,
                region=region,
                extra=f"{base_family}_{curvature_2dp:.2f}",
            )
            base = generate_spacetime_order(
                base_family,
                n_pts,
                dim,
                region,
                s_seed,
                curvature=curvature_2dp,
                backend="python",
                verify_poset=False,
            )
            links_list.append(hasse_links_bitsets(base.future_masks))
        entry["links_bitsets"] = links_list
        entry["dim"] = dim
        entry["region"] = region
    else:
        import numpy as np

        link_triples: list[tuple[Any, Any, Any]] = []
        for c_idx in range(n_cal):
            s_seed = derive_world_seed(
                "perturbed_cal_base",
                n_pts,
                "cal",
                c_idx,
                dim=dim,
                region=region,
                extra=f"{base_family}_{curvature_2dp:.2f}",
            )
            base = generate_spacetime_order(
                base_family,
                n_pts,
                dim,
                region,
                s_seed,
                curvature=curvature_2dp,
                backend="numpy",
                verify_poset=False,
            )
            bl = hasse_links(base.adj).astype(np.bool_, copy=False)
            rows, cols = np.nonzero(bl)
            p_seed = derive_world_seed("perturbed_cal_noise", n_pts, "cal", c_idx, dim=dim, region=region)
            rng_c = np.random.default_rng(p_seed)
            u_del = rng_c.random(rows.size, dtype=np.float32)
            link_triples.append((rows.astype(np.int32), cols.astype(np.int32), u_del))
        entry["link_triples"] = link_triples

    # Link triples are tiny (~0.3 MB per geometry at N=1024); keep up to 64 geometries hot
    while len(_PERTURBED_BASE_CACHE) >= 64:
        _PERTURBED_BASE_CACHE.popitem(last=False)
    _PERTURBED_BASE_CACHE[key] = entry
    return entry


def _eval_perturbed_cal_f2(base_entry: dict[str, Any], qd: float, qa: float) -> float:
    """Fast exact ``C2``-only mean ``f2`` over CRN calibration bases (zero matrix unpack)."""
    n_pts = int(base_entry["n_pts"])
    n_cal = int(base_entry["n_cal"])
    denom = float(n_pts * (n_pts - 1))
    vals: list[float] = []
    if base_entry["backend"] == "python":
        dim = base_entry["dim"]
        region = base_entry["region"]
        for c_idx, bl in enumerate(base_entry["links_bitsets"]):
            p_seed = derive_world_seed("perturbed_cal_noise", n_pts, "cal", c_idx, dim=dim, region=region)
            masks = _apply_perturbation_and_reclose_bitsets(bl, n_pts, qd, qa, random.Random(p_seed))
            c2 = sum(m.bit_count() for m in masks)
            vals.append((2.0 * c2) / denom)
    else:
        import numpy as np

        qa32 = np.float32(qa)
        link_triples = base_entry["link_triples"]
        u_add_shared = _get_shared_u_add_cal(n_pts, n_cal) if qa > 0.0 else None
        for c_idx in range(n_cal):
            rows, cols, u_del = link_triples[c_idx]
            keep = u_del >= qd
            if qa > 0.0 and u_add_shared is not None:
                if qa < u_add_shared["sparse_cutoff"]:
                    sv, sr, sc = u_add_shared["sparse"][c_idx]
                    k_end = int(np.searchsorted(sv, qa32, side="left"))
                    raw_masks = [0] * n_pts
                    for r, c in zip(rows[keep].tolist(), cols[keep].tolist()):
                        raw_masks[r] |= 1 << c
                    if k_end > 0:
                        for r, c in zip(sr[:k_end].tolist(), sc[:k_end].tolist()):
                            raw_masks[r] |= 1 << c
                else:
                    raw = u_add_shared["dense"][c_idx] < qa32
                    if bool(np.any(keep)):
                        raw[rows[keep], cols[keep]] = True
                    raw_masks = _numpy_to_bitsets(raw)
            else:
                raw_masks = [0] * n_pts
                for r, c in zip(rows[keep].tolist(), cols[keep].tolist()):
                    raw_masks[r] |= 1 << c
            c2 = _transitive_closure_dag_c2_only(raw_masks)
            vals.append((2.0 * c2) / denom)
    return math.fsum(vals) / float(len(vals))


def _s_to_perturbed_params(s: float, default_q_del: float) -> tuple[float, float]:
    """Map monotone 1D coordinate ``s in [-1, 1]`` to ``(q_del, q_add)``."""
    if s >= 0.0:
        return default_q_del, min(1.0, max(0.0, s))
    return min(1.0, max(default_q_del, default_q_del + (-s) * (1.0 - default_q_del))), 0.0


@lru_cache(maxsize=4096)
def calibrate_perturbed_params(
    n_pts: int,
    base_family: str,
    dim: int,
    region: str,
    curvature_2dp: float,
    target_f2_3dp: float,
    default_q_del_2dp: float = 0.25,
) -> tuple[float, float]:
    """Calibrate population ``(q_del, q_add)`` via a lazy-extending monotone knot curve.

    Uses a two-level cache:
      1. Outer ``@lru_cache(maxsize=4096)`` on quantized ``target_f2_3dp``;
      2. Persistent monotone knot cache ``_PERTURBED_CURVE_CACHE`` per
         ``(N, base_family, dim, region, curvature_2dp, default_q_del_2dp)`` with bracketed
         linear interpolation (``0`` closures once bracketed within ``0.012``) + damped
         secant/bisection refinement (`<= 0.0025` target tolerance, fail-closed residual `<= 0.01`).
    """
    target_f2 = float(target_f2_3dp)
    default_q_del = float(default_q_del_2dp)
    if not (0.0 < target_f2 < 1.0):
        raise OrderValidationError(f"target_f2 must lie in (0, 1), got {target_f2}")
    if not (0.0 < default_q_del < 1.0):
        raise OrderValidationError(f"default_q_del must lie in (0, 1), got {default_q_del}")

    cal_backend = "numpy" if _has_numpy() else "python"
    curve_key = (n_pts, base_family, dim, region, curvature_2dp, default_q_del, cal_backend)
    knots = _PERTURBED_CURVE_CACHE.get(curve_key)
    base_entry: dict[str, Any] | None = None

    def _eval_s(s_val: float) -> float:
        nonlocal base_entry
        if base_entry is None:
            base_entry = _get_perturbed_cal_bases(n_pts, base_family, dim, region, curvature_2dp)
        qd, qa = _s_to_perturbed_params(s_val, default_q_del)
        return _eval_perturbed_cal_f2(base_entry, qd, qa)

    def _insert_knot(k_list: list[tuple[float, float]], s_val: float, f2_val: float) -> None:
        # Insert maintaining sorted s order and non-decreasing f2 envelope
        idx = 0
        while idx < len(k_list) and k_list[idx][0] < s_val:
            idx += 1
        if idx < len(k_list) and abs(k_list[idx][0] - s_val) < 1e-12:
            k_list[idx] = (s_val, f2_val)
        else:
            k_list.insert(idx, (s_val, f2_val))

    if knots is None:
        f2_0 = _eval_s(0.0)
        knots = [(-1.0, 0.0), (0.0, f2_0), (1.0, 1.0)]
        _PERTURBED_CURVE_CACHE[curve_key] = knots

    def _find_bracket(k_list: list[tuple[float, float]]) -> tuple[int, int]:
        lo_i = 0
        hi_i = len(k_list) - 1
        for i in range(len(k_list) - 1):
            if k_list[i][1] <= target_f2 <= k_list[i + 1][1]:
                return i, i + 1
            if k_list[i][1] <= target_f2:
                lo_i = i
        for i in range(lo_i + 1, len(k_list)):
            if k_list[i][1] >= target_f2:
                hi_i = i
                break
        return lo_i, hi_i

    lo_i, hi_i = _find_bracket(knots)
    s_lo, f_lo = knots[lo_i]
    s_hi, f_hi = knots[hi_i]

    # Fast path: tight cached bracket -> instant linear interpolation (0 closures!)
    if (f_hi - f_lo) <= 0.012 and (f_lo <= target_f2 <= f_hi):
        frac = (target_f2 - f_lo) / max(f_hi - f_lo, 1e-12)
        s_star = s_lo + frac * (s_hi - s_lo)
        return _s_to_perturbed_params(s_star, default_q_del)

    # Refine bracket with log-aware secant / bisection, recording all evaluated knots for future hits
    best_s = s_lo if abs(f_lo - target_f2) <= abs(f_hi - target_f2) else s_hi
    best_f2 = f_lo if abs(f_lo - target_f2) <= abs(f_hi - target_f2) else f_hi
    for step in range(18):
        if abs(best_f2 - target_f2) <= 0.0025:
            break
        if (f_hi - f_lo) <= 0.006 and (f_lo <= target_f2 <= f_hi):
            frac = (target_f2 - f_lo) / max(f_hi - f_lo, 1e-12)
            s_cand = s_lo + frac * (s_hi - s_lo)
            f_cand = _eval_s(s_cand)
            _insert_knot(knots, s_cand, f_cand)
            if abs(f_cand - target_f2) < abs(best_f2 - target_f2):
                best_s, best_f2 = s_cand, f_cand
            break

        if s_lo == 0.0 and s_hi > 1e-7:
            # Handle both dense 2D bases (need tiny qa ~ 1e-6) and sparse 4D/5D bases smoothly
            if s_hi >= 0.99 and step == 0:
                s_mid = min(0.05, max(1e-5, (target_f2 - f_lo) / float(max(n_pts, 4))))
            else:
                s_mid = 0.25 * s_hi
        elif s_lo > 0.0 and (s_hi / s_lo) > 8.0:
            s_mid = math.sqrt(s_lo * s_hi)
        elif step % 2 == 0 and f_hi > f_lo + 1e-9:
            frac = max(0.2, min(0.8, (target_f2 - f_lo) / (f_hi - f_lo)))
            s_mid = s_lo + frac * (s_hi - s_lo)
        else:
            s_mid = 0.5 * (s_lo + s_hi)

        if abs(s_hi - s_lo) <= 1e-9:
            break
        f_mid = _eval_s(s_mid)
        _insert_knot(knots, s_mid, f_mid)
        if abs(f_mid - target_f2) < abs(best_f2 - target_f2):
            best_s, best_f2 = s_mid, f_mid
        if f_mid < target_f2:
            s_lo, f_lo = s_mid, f_mid
        else:
            s_hi, f_hi = s_mid, f_mid

    q_del_star, q_add_star = _s_to_perturbed_params(best_s, default_q_del)
    residual = abs(best_f2 - target_f2)
    if residual > 0.01:
        raise OrderValidationError(
            f"Trap 1 perturbed calibration infeasible: residual |{best_f2:.5f} - {target_f2:.5f}| = {residual:.5f} > 0.01 "
            f"(N={n_pts}, base={base_family}, dim={dim}, region={region}, q_del={q_del_star:.4f}, q_add={q_add_star:.5f})"
        )
    return (q_del_star, q_add_star)


def _has_numpy() -> bool:
    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def generate_perturbed_sprinkling_order(
    n_pts: int,
    seed: int,
    *,
    base_family: str = "flat",
    dim: int = 4,
    region: str = "double_cone",
    curvature: float = 0.0,
    q_del: float = 0.25,
    q_add: float | None = None,
    matched: bool = False,
    target_f2: float | None = None,
    backend: str = "python",
    verify_poset: bool = True,
) -> CausalOrderSample:
    """Perturb a flat/dS sprinkling (delete links + add acyclic shortcuts) and transitively re-close (label = 0)."""
    if base_family not in ("flat", "ds"):
        raise OrderValidationError(f"perturbed_sprinkling base_family must be 'flat' or 'ds', got {base_family!r}")
    be = _resolve_backend(backend)
    curv = 0.0 if base_family == "flat" else (float(curvature) if curvature > 0.0 else 1.0)

    if matched:
        if target_f2 is None:
            raise OrderValidationError("matched=True requires target_f2 for perturbed_sprinkling")
        qd, qa = calibrate_perturbed_params(
            n_pts,
            base_family,
            dim,
            region,
            round(curv, 2),
            round(float(target_f2), 3),
            default_q_del_2dp=round(float(q_del), 2),
        )
    else:
        qd = float(q_del)
        qa = (0.5 / float(n_pts)) if q_add is None else float(q_add)
        if not (0.0 <= qd <= 1.0 and 0.0 <= qa <= 1.0):
            raise OrderValidationError(f"Perturbation rates must lie in [0, 1], got q_del={qd}, q_add={qa}")
        if qd == 0.0 and qa == 0.0:
            raise OrderValidationError("perturbed_sprinkling requires nonzero q_del or q_add")

    base_seed = derive_world_seed("perturbed_base", n_pts, "gen", int(seed), dim=dim, region=region, extra=base_family)
    noise_seed = derive_world_seed("perturbed_noise", n_pts, "gen", int(seed), dim=dim, region=region, extra=base_family)
    base = generate_spacetime_order(
        base_family,
        n_pts,
        dim,
        region,
        base_seed,
        curvature=curv,
        backend=be,
        verify_poset=False,
    )

    if be == "python":
        links = hasse_links_bitsets(base.future_masks)
        masks = _apply_perturbation_and_reclose_bitsets(links, n_pts, qd, qa, random.Random(noise_seed))
        adj = None
    elif be == "numpy":
        import numpy as np

        links = hasse_links(base.adj)
        adj = _apply_perturbation_and_reclose_numpy(links, qd, qa, np.random.default_rng(noise_seed))
        masks = None
    else:
        links = hasse_links(base.adj)
        adj = _apply_perturbation_and_reclose_torch(links, qd, qa, noise_seed)
        masks = None

    return _finalize_sample(
        n_pts,
        masks,
        adj,
        backend=be,
        label=0,
        family="perturbed_sprinkling",
        dim=None,
        curvature=None,
        region=None,
        params={
            "base_family": base_family,
            "base_dim": dim,
            "base_region": region,
            "base_curvature": curv,
            "q_del": qd,
            "q_add": qa,
            "matched": bool(matched),
            "target_f2": target_f2,
        },
        seed=seed,
        verify_poset=verify_poset,
    )


# ---------------------------------------------------------------------------
# Non-Spacetime Family 4: Regular / Lightly Jittered Causal Lattices (d = 2..5)
# ---------------------------------------------------------------------------
def _lattice_grid_shape(n_pts: int, dim: int, target_f2: float | None = None) -> tuple[int, ...]:
    """Choose near-cubic integer grid shape ``(n_t, n_1, ..., n_{d-1})`` with product ``>= n_pts``."""
    if dim not in TRAIN_DIMS:
        raise OrderValidationError(f"Lattice dim must be in {TRAIN_DIMS}, got {dim}")
    side = max(2, int(math.floor(n_pts ** (1.0 / float(dim)))))
    shape = [side] * dim
    # Keep n_t modest if target_f2 is very small so vertical-column pairs <= target_f2
    if target_f2 is not None and target_f2 < 0.08:
        max_nt = max(2, int(math.floor(0.75 * target_f2 * n_pts)) + 1)
        if shape[0] > max_nt:
            shape[0] = max_nt
    idx = dim - 1
    while math.prod(shape) < n_pts:
        shape[idx] += 1
        idx = (idx - 1) if idx > 1 else (dim - 1)
        if target_f2 is None or target_f2 >= 0.08:
            # Allow n_t to grow round-robin as well
            if math.prod(shape) < n_pts and idx == dim - 1:
                shape[0] += 1
    return tuple(shape)


def _generate_lattice_base_coords_stdlib(
    n_pts: int,
    dim: int,
    shape: tuple[int, ...],
    jitter: float,
    seed: int,
) -> list[tuple[float, ...]]:
    """Build ``n_pts`` points from ``Z^d`` grid of given ``shape`` with optional light jitter."""
    rng = random.Random(int(seed))
    # Enumerate grid points ordered by distance from spatial center then time so trimming is symmetric
    centers = [0.5 * (s - 1) for s in shape]
    grid_pts: list[tuple[float, tuple[int, ...]]] = []

    def _recurse(axis: int, prefix: list[int]) -> None:
        if axis == dim:
            r2 = math.fsum((prefix[k] - centers[k]) ** 2 for k in range(dim))
            grid_pts.append((r2, tuple(prefix)))
            return
        for c in range(shape[axis]):
            prefix.append(c)
            _recurse(axis + 1, prefix)
            prefix.pop()

    _recurse(0, [])
    grid_pts.sort(key=lambda item: (item[0], item[1]))
    chosen = [pt for _, pt in grid_pts[:n_pts]]

    out: list[tuple[float, ...]] = []
    for pt in chosen:
        if jitter > 0.0:
            jpt = tuple(float(c) + rng.uniform(-jitter, jitter) for c in pt)
        else:
            jpt = tuple(float(c) for c in pt)
        out.append(jpt)
    out.sort(key=lambda p: p[0])
    return out


@lru_cache(maxsize=256)
def _lattice_ratio_quantiles(
    n_pts: int,
    dim: int,
    shape: tuple[int, ...],
    jitter_rounded: float,
) -> tuple[int, tuple[float, ...]]:
    """Pre-compute compact 1,001-point exact quantile table of ``||dx_ij|| / dt_ij`` once per grid."""
    ref_seed = derive_world_seed("lattice_cal", n_pts, "cal", 0, dim=dim, extra=f"{jitter_rounded:.4f}_{shape}")
    pts = _generate_lattice_base_coords_stdlib(n_pts, dim, shape, jitter_rounded, ref_seed)
    if _has_numpy():
        import numpy as np

        arr = np.asarray(pts, dtype=np.float64)
        t = arr[:, 0]
        dt = t[None, :] - t[:, None]
        x = arr[:, 1:]
        dist2 = np.zeros((n_pts, n_pts), dtype=np.float64)
        for k in range(x.shape[1]):
            dk = x[None, :, k] - x[:, None, k]
            dist2 += dk * dk
        pos = dt > 1e-12
        ratios = np.sort(np.sqrt(dist2[pos]) / dt[pos])
        n_pos = int(ratios.size)
        if n_pos == 0:
            return 0, ()
        q_idx = np.linspace(0, n_pos - 1, 1001)
        q_vals = np.interp(q_idx, np.arange(n_pos, dtype=np.float64), ratios)
        return n_pos, tuple(float(v) for v in q_vals.tolist())

    ratio_list: list[float] = []
    for i in range(n_pts):
        ti = pts[i][0]
        for j in range(i + 1, n_pts):
            dt = pts[j][0] - ti
            if dt > 1e-12:
                dist = math.sqrt(math.fsum((pts[j][k] - pts[i][k]) ** 2 for k in range(1, dim)))
                ratio_list.append(dist / dt)
    ratio_list.sort()
    n_pos = len(ratio_list)
    if n_pos == 0:
        return 0, ()
    q_table: list[float] = []
    for q_i in range(1001):
        pos_f = (q_i / 1000.0) * float(n_pos - 1)
        i0 = int(math.floor(pos_f))
        i1 = min(n_pos - 1, i0 + 1)
        frac = pos_f - float(i0)
        q_table.append(ratio_list[i0] * (1.0 - frac) + ratio_list[i1] * frac)
    return n_pos, tuple(q_table)


@lru_cache(maxsize=2048)
def calibrate_lattice_alpha(
    n_pts: int,
    dim: int,
    target_f2_rounded: float,
    jitter_rounded: float,
) -> tuple[tuple[int, ...], float]:
    """Calibrate population temporal aspect ratio ``alpha = dt/dx`` via cached ratio quantiles."""
    target_f2 = float(target_f2_rounded)
    if not (0.0 < target_f2 < 1.0):
        raise OrderValidationError(f"target_f2 must lie in (0, 1), got {target_f2}")
    shape = _lattice_grid_shape(n_pts, dim, target_f2=target_f2)
    n_pos, q_table = _lattice_ratio_quantiles(n_pts, dim, shape, jitter_rounded)
    k_target = int(round(target_f2 * n_pts * (n_pts - 1) / 2.0))
    if n_pos == 0 or k_target > n_pos:
        raise OrderValidationError(
            f"Trap 1 impossible target: {dim}D lattice shape {shape} has at most {n_pos} time-ordered pairs, need {k_target}"
        )
    if k_target <= 0:
        return shape, 1e-6
    if k_target >= n_pos:
        return shape, float(q_table[-1]) * 1.05 + 1e-3
    pos_f = ((float(k_target) - 0.5) / float(max(1, n_pos - 1))) * 1000.0
    pos_f = max(0.0, min(1000.0, pos_f))
    i0 = int(math.floor(pos_f))
    i1 = min(1000, i0 + 1)
    frac = pos_f - float(i0)
    alpha = q_table[i0] * (1.0 - frac) + q_table[i1] * frac
    return shape, max(1e-6, alpha)


def generate_lattice_order(
    n_pts: int,
    dim: int,
    seed: int,
    *,
    alpha: float | None = None,
    jitter: float = MIN_MATCHED_LATTICE_JITTER,
    matched: bool = False,
    target_f2: float | None = None,
    backend: str = "python",
    verify_poset: bool = True,
) -> CausalOrderSample:
    """Generate a regular or lightly jittered ``Z^d`` causal lattice order (label = 0).

    Note on ``matched=True``: rational integer lattices (``jitter == 0``) have large lightcone
    ratio ties that prevent continuous ``f2`` matching, so ``matched=True`` enforces an effective
    minimum jitter of ``MIN_MATCHED_LATTICE_JITTER = 0.02`` (recorded in ``params`` alongside
    ``effective_jitter_clamped``). For an exact zero-jitter crystal, pass ``matched=False, jitter=0.0``.
    """
    if n_pts < 2:
        raise OrderValidationError(f"n_pts must be >= 2, got {n_pts}")
    if dim not in TRAIN_DIMS:
        raise OrderValidationError(f"Lattice dim must be in {TRAIN_DIMS}, got {dim}")
    if jitter < 0.0 or jitter >= 0.45:
        raise OrderValidationError(f"Lattice jitter must lie in [0, 0.45), got {jitter}")

    jitter_clamped = False
    if matched:
        if target_f2 is None:
            raise OrderValidationError("matched=True requires target_f2 for lattice")
        if jitter < MIN_MATCHED_LATTICE_JITTER:
            eff_jitter = MIN_MATCHED_LATTICE_JITTER
            jitter_clamped = True
        else:
            eff_jitter = jitter
        shape, eff_alpha = calibrate_lattice_alpha(n_pts, dim, round(float(target_f2), 3), round(eff_jitter, 4))
    else:
        eff_jitter = jitter
        shape = _lattice_grid_shape(n_pts, dim, target_f2=None)
        eff_alpha = 1.05 if alpha is None else float(alpha)
        if eff_alpha <= 0.0:
            raise OrderValidationError(f"Lattice aspect alpha must be > 0, got {eff_alpha}")

    be = _resolve_backend(backend)
    raw_pts = _generate_lattice_base_coords_stdlib(n_pts, dim, shape, eff_jitter, seed)
    scaled_pts = [(eff_alpha * pt[0], *pt[1:]) for pt in raw_pts]

    # Small margin 1e-12 avoids IEEE-754 null-cone rounding breaking transitivity on rational grids
    masks, adj = coords_to_causal_adj(scaled_pts, backend=be, eps_margin=1e-12)
    return _finalize_sample(
        n_pts,
        masks,
        adj,
        backend=be,
        label=0,
        family="lattice",
        dim=None,
        curvature=None,
        region=None,
        params={
            "lattice_dim": dim,
            "grid_shape": list(shape),
            "alpha": eff_alpha,
            "requested_jitter": jitter,
            "jitter": eff_jitter,
            "effective_jitter_clamped": jitter_clamped,
            "matched": bool(matched),
            "target_f2": target_f2,
        },
        seed=seed,
        verify_poset=verify_poset,
    )


# ---------------------------------------------------------------------------
# Unified Training World Dispatcher & On-the-Fly Balanced Streamer
# ---------------------------------------------------------------------------
def generate_training_world(
    family: str,
    n_pts: int,
    seed: int,
    *,
    backend: str = "python",
    verify_poset: bool = True,
    **kwargs: Any,
) -> CausalOrderSample:
    """Unified dispatcher for all Round 8 ORDER training world families."""
    fam = str(family).strip().lower()
    if fam in SPACETIME_FAMILIES:
        dim = int(kwargs.pop("dim", 4))
        region = str(kwargs.pop("region", "double_cone"))
        return generate_spacetime_order(
            fam,
            n_pts,
            dim,
            region,
            seed,
            backend=backend,
            verify_poset=verify_poset,
            **kwargs,
        )
    if fam == "layered":
        k_layers = int(kwargs.pop("k_layers", 3))
        return generate_layered_order(
            n_pts,
            k_layers,
            seed,
            backend=backend,
            verify_poset=verify_poset,
            **kwargs,
        )
    if fam == "transitive_percolation":
        return generate_transitive_percolation_order(
            n_pts,
            seed,
            backend=backend,
            verify_poset=verify_poset,
            **kwargs,
        )
    if fam == "perturbed_sprinkling":
        return generate_perturbed_sprinkling_order(
            n_pts,
            seed,
            backend=backend,
            verify_poset=verify_poset,
            **kwargs,
        )
    if fam == "lattice":
        dim = int(kwargs.pop("dim", 4))
        return generate_lattice_order(
            n_pts,
            dim,
            seed,
            backend=backend,
            verify_poset=verify_poset,
            **kwargs,
        )
    raise OrderValidationError(f"Unknown ORDER training world family {family!r}")


def _paired_f2_within_bounds(
    f2: float,
    *,
    f2_min: float = PAIRED_F2_MIN,
    f2_max: float = PAIRED_F2_MAX,
) -> bool:
    """Return True iff ``f2`` lies within the valid paired Trap-1 range ``[f2_min, f2_max]``."""
    return float(f2_min) <= float(f2) <= float(f2_max)


def _iter_stratified_pairs(
    n_pts: int,
    count_per_class: int,
    split: str,
    batch_seed: int,
    *,
    matched: bool = True,
    backend: str = "python",
    verify_poset: bool = True,
    f2_min: float = PAIRED_F2_MIN,
    f2_max: float = PAIRED_F2_MAX,
    max_f2_retries: int = MAX_PAIRED_F2_RESAMPLE_RETRIES,
    rejection_stats: dict[str, Any] | None = None,
) -> Iterator[tuple[int, CausalOrderSample, CausalOrderSample, float]]:
    """Yield stratified 1:1 ``(idx, spacetime_sample, fake_sample, aspect)`` pairs.

    Stratifies ``(dim, region)`` evenly across the 4 fake training families so each fake family
    sees a balanced spread of spacetime geometries while matching each fake order directly to its
    paired spacetime order's exact ``f2``. When ``matched=True``, any spacetime draw outside
    ``[f2_min, f2_max]`` (default ``[0.002, 0.95]``) is dropped and deterministically resampled
    rather than clamping ``target_f2`` (eliminating the low-``f2`` "almost empty => spacetime"
    leak); raises ``RuntimeError`` fail-closed if no in-range sample is found within
    ``max_f2_retries``.
    """
    if count_per_class < 1:
        raise OrderValidationError(f"count_per_class must be >= 1, got {count_per_class}")
    if not (0.0 < float(f2_min) < float(f2_max) < 1.0):
        raise OrderValidationError(
            f"Require 0 < f2_min < f2_max < 1, got f2_min={f2_min}, f2_max={f2_max}"
        )
    if int(max_f2_retries) < 0:
        raise OrderValidationError(f"max_f2_retries must be >= 0, got {max_f2_retries}")

    stats = rejection_stats if rejection_stats is not None else {}
    stats["f2_min"] = float(f2_min)
    stats["f2_max"] = float(f2_max)
    stats["n_pairs_requested"] = int(count_per_class)
    stats["n_spacetime_draws"] = 0
    stats["n_rejected_total"] = 0
    stats["n_rejected_below_min"] = 0
    stats["n_rejected_above_max"] = 0
    stats["n_pairs_requiring_resample"] = 0
    stats["n_config_resamples"] = 0
    stats["rejection_rate"] = 0.0

    sched_rng = random.Random(int(batch_seed))
    be = _resolve_backend(backend)
    sp_fams = ("flat", "ds", "ads")
    fk_fams = ("layered", "transitive_percolation", "perturbed_sprinkling", "lattice")

    # Build deterministic stratified (dim, region, fk_fam) schedule cycles
    strata = [(d, r) for d in TRAIN_DIMS for r in TRAIN_REGIONS]
    schedule: list[tuple[int, str, str]] = []
    fk_cycle_offset = 0
    while len(schedule) < count_per_class:
        block_strata = list(strata)
        sched_rng.shuffle(block_strata)
        fk_order = list(fk_fams)
        sched_rng.shuffle(fk_order)
        for j, (d, r) in enumerate(block_strata):
            fk_f = fk_order[(j + fk_cycle_offset) % len(fk_order)]
            schedule.append((d, r, fk_f))
        fk_cycle_offset = (fk_cycle_offset + 1) % len(fk_fams)

    for idx in range(count_per_class):
        dim, region, fk_fam = schedule[idx]
        sp_fam = sp_fams[sched_rng.randrange(len(sp_fams))]
        aspect = SLAB_ASPECT_CHOICES[sched_rng.randrange(len(SLAB_ASPECT_CHOICES))] if region == "slab" else DEFAULT_SLAB_ASPECT
        curv = 0.0
        if sp_fam == "ds":
            curv = DS_H_TAU_GRID[sched_rng.randrange(len(DS_H_TAU_GRID))]
        elif sp_fam == "ads":
            curv = ADS_CHI_GRID[sched_rng.randrange(len(ADS_CHI_GRID))]

        sp_sample: CausalOrderSample | None = None
        last_f2 = float("nan")
        pair_rejections = 0
        retry_rng: random.Random | None = None
        for retry in range(int(max_f2_retries) + 1):
            extra = (
                f"b{batch_seed}_c{curv}_a{aspect}"
                if retry == 0
                else f"b{batch_seed}_c{curv}_a{aspect}_r{retry}"
            )
            sp_seed = derive_world_seed(sp_fam, n_pts, split, idx, dim=dim, region=region, extra=extra)
            cand = generate_spacetime_order(
                sp_fam, n_pts, dim, region, sp_seed, curvature=curv, aspect=aspect, backend=be, verify_poset=verify_poset
            )
            stats["n_spacetime_draws"] += 1
            last_f2 = float(cand.f2)
            if (not matched) or _paired_f2_within_bounds(cand.f2, f2_min=f2_min, f2_max=f2_max):
                sp_sample = cand
                break
            pair_rejections += 1
            stats["n_rejected_total"] += 1
            if cand.f2 < float(f2_min):
                stats["n_rejected_below_min"] += 1
            else:
                stats["n_rejected_above_max"] += 1
            if retry >= 3:
                if retry_rng is None:
                    retry_rng = random.Random(
                        derive_world_seed("f2_retry_cfg", n_pts, split, idx, extra=f"b{batch_seed}")
                    )
                stats["n_config_resamples"] += 1
                if retry >= 15:
                    dim, region = strata[retry_rng.randrange(len(strata))]
                sp_fam = sp_fams[retry_rng.randrange(len(sp_fams))]
                aspect = (
                    SLAB_ASPECT_CHOICES[retry_rng.randrange(len(SLAB_ASPECT_CHOICES))]
                    if region == "slab"
                    else DEFAULT_SLAB_ASPECT
                )
                curv = 0.0
                if sp_fam == "ds":
                    curv = DS_H_TAU_GRID[retry_rng.randrange(len(DS_H_TAU_GRID))]
                elif sp_fam == "ads":
                    curv = ADS_CHI_GRID[retry_rng.randrange(len(ADS_CHI_GRID))]

        if pair_rejections > 0:
            stats["n_pairs_requiring_resample"] += 1
        stats["rejection_rate"] = stats["n_rejected_total"] / float(max(1, stats["n_spacetime_draws"]))

        if sp_sample is None or (matched and not _paired_f2_within_bounds(sp_sample.f2, f2_min=f2_min, f2_max=f2_max)):
            raise RuntimeError(
                f"Trap 1 paired f2 range [{f2_min}, {f2_max}] infeasible after {max_f2_retries} retries "
                f"(N={n_pts}, idx={idx}, last_f2={last_f2:.6f})"
            )

        # Match non-spacetime world directly to the accepted spacetime order's exact f2 (zero clamping)
        target_f2 = sp_sample.f2
        fk_seed = derive_world_seed(fk_fam, n_pts, split, idx, extra=f"b{batch_seed}")
        fk_kwargs: dict[str, Any] = {"matched": matched, "target_f2": target_f2 if matched else None}
        if fk_fam == "layered":
            valid_ks = [
                k for k in LAYERED_K_VALUES if (not matched) or layered_expected_f2(n_pts, k, 1.0) > target_f2 + 0.005
            ]
            if not valid_ks:
                capable_fams = ("transitive_percolation", "perturbed_sprinkling", "lattice")
                fk_fam = capable_fams[sched_rng.randrange(len(capable_fams))]
                fk_seed = derive_world_seed(fk_fam, n_pts, split, idx, extra=f"b{batch_seed}_hi")
            else:
                fk_kwargs["k_layers"] = valid_ks[sched_rng.randrange(len(valid_ks))]
        if fk_fam == "lattice":
            fk_kwargs["dim"] = dim
        elif fk_fam == "perturbed_sprinkling":
            fk_kwargs["base_family"] = "flat" if sched_rng.random() < 0.5 else "ds"
            fk_kwargs["dim"] = dim
            fk_kwargs["region"] = region
            fk_kwargs["q_del"] = PERTURBED_Q_DEL_CHOICES[sched_rng.randrange(len(PERTURBED_Q_DEL_CHOICES))]

        fk_sample = generate_training_world(fk_fam, n_pts, fk_seed, backend=be, verify_poset=verify_poset, **fk_kwargs)
        yield idx, sp_sample, fk_sample, aspect


def generate_stratified_matched_batch(
    n_pts: int,
    count_per_class: int,
    split: str,
    batch_seed: int,
    *,
    matched: bool = True,
    backend: str = "python",
    verify_poset: bool = True,
    enforce_trap1: bool = True,
    max_mean_f2_diff: float | None = None,
    f2_min: float = PAIRED_F2_MIN,
    f2_max: float = PAIRED_F2_MAX,
    max_f2_retries: int = MAX_PAIRED_F2_RESAMPLE_RETRIES,
) -> dict[str, Any]:
    """Generate a stratified 1:1 paired training batch with per-family paired Trap-1 verification.

    Returns generator-side ``spacetime_samples``, ``fake_samples``, ``pairs``, ``trap1_report``,
    ``f2_rejection_stats``, and stripped/shuffled ``model_inputs`` ready for ``ORDER-2`` / ``ORDER-3``.
    """
    be = _resolve_backend(backend)
    sp_list: list[CausalOrderSample] = []
    fk_list: list[CausalOrderSample] = []
    pairs: list[tuple[CausalOrderSample, CausalOrderSample]] = []
    model_inputs: list[tuple[ModelInputOrder, dict[str, Any]]] = []
    f2_rejection_stats: dict[str, Any] = {}

    for idx, sp_sample, fk_sample, aspect in _iter_stratified_pairs(
        n_pts,
        count_per_class,
        split,
        batch_seed,
        matched=matched,
        backend=be,
        verify_poset=verify_poset,
        f2_min=f2_min,
        f2_max=f2_max,
        max_f2_retries=max_f2_retries,
        rejection_stats=f2_rejection_stats,
    ):
        sp_list.append(sp_sample)
        fk_list.append(fk_sample)
        pairs.append((sp_sample, fk_sample))

        sp_perm_seed = derive_world_seed("perm_sp", n_pts, split, idx, extra=f"b{batch_seed}")
        sp_input = to_model_input(sp_sample, sp_perm_seed, output_backend=be, verify_poset=False)
        model_inputs.append(
            (
                sp_input,
                {
                    "label": 1,
                    "family": sp_sample.family,
                    "dim": sp_sample.dim,
                    "curvature": sp_sample.curvature,
                    "region": sp_sample.region,
                    "aspect": aspect,
                    "f2": sp_sample.f2,
                    "pair_index": idx,
                },
            )
        )

        fk_perm_seed = derive_world_seed("perm_fk", n_pts, split, idx, extra=f"b{batch_seed}")
        fk_input = to_model_input(fk_sample, fk_perm_seed, output_backend=be, verify_poset=False)
        model_inputs.append(
            (
                fk_input,
                {
                    "label": 0,
                    "family": fk_sample.family,
                    "dim": None,
                    "curvature": None,
                    "region": None,
                    "f2": fk_sample.f2,
                    "paired_spacetime_f2": sp_sample.f2,
                    "pair_index": idx,
                },
            )
        )

    trap1_report: dict[str, Any] | None = None
    if enforce_trap1:
        trap1_report = assert_trap1_paired_families(pairs, max_mean_f2_diff=max_mean_f2_diff)

    return {
        "n_elements": n_pts,
        "count_per_class": count_per_class,
        "spacetime_samples": sp_list,
        "fake_samples": fk_list,
        "pairs": pairs,
        "model_inputs": model_inputs,
        "trap1_report": trap1_report,
        "f2_rejection_stats": f2_rejection_stats,
    }


def iter_balanced_training_batch(
    n_pts: int,
    count_per_class: int,
    split: str,
    batch_seed: int,
    *,
    matched: bool = True,
    backend: str = "python",
    verify_poset: bool = True,
    f2_min: float = PAIRED_F2_MIN,
    f2_max: float = PAIRED_F2_MAX,
    max_f2_retries: int = MAX_PAIRED_F2_RESAMPLE_RETRIES,
    rejection_stats: dict[str, Any] | None = None,
) -> Iterator[tuple[ModelInputOrder, dict[str, Any]]]:
    """Stream balanced, stratified ``(ModelInputOrder, target_dict)`` pairs on-the-fly with Trap 1+2+5.

    Every yielded ``ModelInputOrder`` has been shuffled with a deterministic independent permutation
    and strictly stripped of coordinates, times, and generator parameters. The accompanying
    ``target_dict`` holds supervised targets (``label``, ``dim``, ``curvature``, ``family``,
    ``pair_index``, ``paired_spacetime_f2``) strictly outside the model input object.
    """
    be = _resolve_backend(backend)
    for idx, sp_sample, fk_sample, aspect in _iter_stratified_pairs(
        n_pts,
        count_per_class,
        split,
        batch_seed,
        matched=matched,
        backend=be,
        verify_poset=verify_poset,
        f2_min=f2_min,
        f2_max=f2_max,
        max_f2_retries=max_f2_retries,
        rejection_stats=rejection_stats,
    ):
        sp_perm_seed = derive_world_seed("perm_sp", n_pts, split, idx, extra=f"b{batch_seed}")
        sp_input = to_model_input(sp_sample, sp_perm_seed, output_backend=be, verify_poset=False)
        yield sp_input, {
            "label": 1,
            "family": sp_sample.family,
            "dim": sp_sample.dim,
            "curvature": sp_sample.curvature,
            "region": sp_sample.region,
            "aspect": aspect,
            "f2": sp_sample.f2,
            "pair_index": idx,
        }

        fk_perm_seed = derive_world_seed("perm_fk", n_pts, split, idx, extra=f"b{batch_seed}")
        fk_input = to_model_input(fk_sample, fk_perm_seed, output_backend=be, verify_poset=False)
        yield fk_input, {
            "label": 0,
            "family": fk_sample.family,
            "dim": None,
            "curvature": None,
            "region": None,
            "f2": fk_sample.f2,
            "paired_spacetime_f2": sp_sample.f2,
            "pair_index": idx,
        }


# ---------------------------------------------------------------------------
# Known-Bayes-Optimal Synthetic Tasks (For ORDER-3 Calibration Against Bayes Limit)
# ---------------------------------------------------------------------------
def _log_binom_pmf(k: int, n: int, p: float) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)


def bayes_2layer_density_exact_metrics(n_pts: int, p0: float, p1: float) -> dict[str, float]:
    """Exact closed-form Bayes-optimal accuracy for 2-layer poset ``p0`` vs ``p1`` (zero MC noise).

    Both classes are equal-size 2-layer posets ``(m, m)`` with ``m = n_pts // 2`` and i.i.d.
    bipartite edges. Because vertex relabeling is exchangeable, the exact unlabeled Bayes rule
    depends solely on total edge count ``|E| ~ Bin(m^2, p_y)``.
    """
    if n_pts < 4 or (n_pts % 2) != 0:
        raise OrderValidationError(f"Bayes 2-layer task requires even n_pts >= 4, got {n_pts}")
    if not (0.0 < p0 < p1 < 1.0):
        raise OrderValidationError(f"Require 0 < p0 < p1 < 1, got p0={p0}, p1={p1}")
    m = n_pts // 2
    n_pairs = m * m
    # Exact log-likelihood threshold k* where P_1(k) > P_0(k)
    # Sum exact min(P_0(k), P_1(k)) over support around both means (trimmed at 1e-16)
    mu0, sd0 = n_pairs * p0, math.sqrt(n_pairs * p0 * (1.0 - p0))
    mu1, sd1 = n_pairs * p1, math.sqrt(n_pairs * p1 * (1.0 - p1))
    k_lo = max(0, int(math.floor(min(mu0 - 9.0 * sd0, mu1 - 9.0 * sd1))))
    k_hi = min(n_pairs, int(math.ceil(max(mu0 + 9.0 * sd0, mu1 + 9.0 * sd1))))
    bayes_err = 0.0
    for k in range(k_lo, k_hi + 1):
        lp0 = _log_binom_pmf(k, n_pairs, p0)
        lp1 = _log_binom_pmf(k, n_pairs, p1)
        bayes_err += 0.5 * math.exp(min(lp0, lp1))
    return {
        "n_elements": float(n_pts),
        "m_per_layer": float(m),
        "n_bipartite_pairs": float(n_pairs),
        "p0": float(p0),
        "p1": float(p1),
        "exact_bayes_error": float(bayes_err),
        "exact_bayes_accuracy": float(1.0 - bayes_err),
    }


def generate_bayes_2layer_density_sample(
    n_pts: int,
    label: int,
    seed: int,
    *,
    p0: float = 0.40,
    p1: float | None = None,
    target_z: float = 2.0,
    shuffle_rng: Any | None = None,
    backend: str = "python",
) -> tuple[ModelInputOrder | CausalOrderSample, dict[str, float]]:
    """Generate a sample from the exact closed-form 2-layer density Bayes task."""
    if n_pts < 4 or (n_pts % 2) != 0:
        raise OrderValidationError(f"Bayes 2-layer task requires even n_pts >= 4, got {n_pts}")
    if label not in (0, 1):
        raise OrderValidationError(f"label must be 0 or 1, got {label}")
    m = n_pts // 2
    if p1 is None:
        sd = math.sqrt(p0 * (1.0 - p0) / float(m * m))
        p1 = min(0.95, p0 + target_z * sd)
    p = p0 if label == 0 else p1
    sample = generate_layered_order(n_pts, 2, seed, edge_prob=p, matched=False, backend=backend, verify_poset=True)
    metrics = bayes_2layer_density_exact_metrics(n_pts, p0, p1)
    if shuffle_rng is not None:
        return to_model_input(sample, shuffle_rng, output_backend=sample.backend, verify_poset=False), metrics
    return sample, metrics


def bayes_2layer_density_predict(adj: Any, p0: float, p1: float) -> tuple[int, float]:
    """Exact permutation-invariant Bayes log-likelihood ratio classifier for 2-layer density task."""
    inv = compute_order_invariants(adj)
    n = inv["n_elements"]
    m = n // 2
    n_pairs = m * m
    k = inv["c2_pairs"]
    llr = k * math.log(p1 / p0) + (n_pairs - k) * math.log((1.0 - p1) / (1.0 - p0))
    return (1 if llr > 0.0 else 0), float(llr)


def default_bayes_hetero_delta(n_pts: int, p_bar: float = 0.40, snr_scale: float = 16.0) -> float:
    """Scale-invariant ``delta`` yielding ~82-85% Bayes accuracy across ``N in {128..2048}``."""
    m = n_pts // 2
    delta = ((snr_scale / float(m ** 3)) ** 0.25) * math.sqrt(p_bar * (1.0 - p_bar))
    return min(delta, min(p_bar, 1.0 - p_bar) * 0.85)


def generate_bayes_2layer_hetero_sample(
    n_pts: int,
    label: int,
    seed: int,
    *,
    p_bar: float = 0.40,
    delta: float | None = None,
    snr_scale: float = 16.0,
    shuffle_rng: Any | None = None,
    backend: str = "python",
) -> tuple[ModelInputOrder | CausalOrderSample, dict[str, Any]]:
    """Matched-``f2`` known-Bayes-optimal 2-layer poset task (homogeneous vs degree-heterogeneous).

    Both classes have IDENTICAL expected ``f2 = m * p_bar / (2m - 1)``. Class 0 links every
    ``(u in B, v in T)`` independently with ``p_bar``; Class 1 assigns each bottom vertex ``u``
    an i.i.d. Rademacher latent type ``z_u in {-1, +1}`` with edge prob ``p_bar + z_u * delta``.

    Note on labels: because both classes are 2-layer posets (non-spacetime family ``"layered"``),
    ``CausalOrderSample.label`` stays ``0`` for Trap-3 compatibility while the supervised binary
    target for this synthetic Bayes calibration task is returned explicitly as integer
    ``info["task_label"]`` (``0`` = homogeneous, ``1`` = degree-heterogeneous).
    """
    if n_pts < 8 or (n_pts % 2) != 0:
        raise OrderValidationError(f"bayes_2layer_hetero requires even n_pts >= 8, got {n_pts}")
    if label not in (0, 1):
        raise OrderValidationError(f"label must be 0 or 1, got {label}")
    m = n_pts // 2
    eff_delta = default_bayes_hetero_delta(n_pts, p_bar=p_bar, snr_scale=snr_scale) if delta is None else float(delta)
    if not (0.0 < eff_delta < min(p_bar, 1.0 - p_bar)):
        raise OrderValidationError(f"Invalid delta={eff_delta} for p_bar={p_bar}")

    be = _resolve_backend(backend)
    rng = random.Random(int(seed))
    row_probs = [p_bar] * m if label == 0 else [p_bar + (eff_delta if rng.random() < 0.5 else -eff_delta) for _ in range(m)]

    if be == "python":
        masks = [0] * n_pts
        for u in range(m):
            pu = row_probs[u]
            mu = 0
            for v in range(m, n_pts):
                if rng.random() < pu:
                    mu |= 1 << v
            masks[u] = mu
        adj = None
        masks_t: tuple[int, ...] | None = tuple(masks)
    elif be == "numpy":
        import numpy as np

        rng_np = np.random.default_rng(int(seed) ^ 0x5A5A5A5A)
        probs_col = np.asarray(row_probs, dtype=np.float64)[:, None]
        adj = np.zeros((n_pts, n_pts), dtype=np.uint8)
        adj[:m, m:] = (rng_np.random((m, m)) < probs_col).astype(np.uint8)
        masks_t = None
    else:
        import torch

        dev = _resolve_torch_device()
        gen = torch.Generator(device="cpu").manual_seed((int(seed) ^ 0x5A5A5A5A) & ((1 << 63) - 1))
        probs_col = torch.tensor(row_probs, dtype=torch.float64)[:, None]
        adj = torch.zeros((n_pts, n_pts), dtype=torch.uint8, device=dev)
        adj[:m, m:] = (torch.rand((m, m), generator=gen, dtype=torch.float64) < probs_col).to(device=dev, dtype=torch.uint8)
        masks_t = None

    sample = _finalize_sample(
        n_pts,
        masks_t,
        adj,
        backend=be,
        label=0,  # Stored with canonical fake-family validation; task label returned in info dict
        family="layered",
        dim=None,
        curvature=None,
        region=None,
        params={"bayes_task": "bayes_2layer_hetero", "task_label": label, "p_bar": p_bar, "delta": eff_delta},
        seed=seed,
        verify_poset=True,
    )
    info: dict[str, Any] = {
        "task_label": int(label),
        "p_bar": float(p_bar),
        "delta": float(eff_delta),
        "expected_f2": (m * p_bar) / float(2 * m - 1),
    }
    if shuffle_rng is not None:
        return to_model_input(sample, shuffle_rng, output_backend=be, verify_poset=False), info
    return sample, info


def bayes_2layer_hetero_llr(adj: Any, p_bar: float, delta: float) -> tuple[int, float]:
    """Exact permutation-invariant Bayes log-likelihood ratio for ``bayes_2layer_hetero``.

    Recovers the bottom-layer out-degree multiset purely from the unlabeled adjacency matrix
    (invariant under any vertex permutation!) and evaluates the exact marginal mixture LLR.
    """
    inv = compute_order_invariants(adj)
    n = inv["n_elements"]
    if (n % 2) != 0:
        raise OrderValidationError(f"Expected even n_elements, got {n}")
    m = n // 2
    out_degs = inv["out_degrees"]
    in_degs = inv["in_degrees"]

    # Bottom vertices have out_deg > 0 and in_deg == 0; pad with isolated vertices (if any) up to m
    bottom_degs = [out_degs[i] for i in range(n) if out_degs[i] > 0 and in_degs[i] == 0]
    if len(bottom_degs) < m:
        bottom_degs.extend([0] * (m - len(bottom_degs)))
    elif len(bottom_degs) > m:
        raise OrderValidationError(f"Poset is not a balanced 2-layer poset (found {len(bottom_degs)} bottom nodes > {m})")

    pp = p_bar + delta
    pm = p_bar - delta
    log_rp_1 = math.log(pp / p_bar)
    log_rp_0 = math.log((1.0 - pp) / (1.0 - p_bar))
    log_rm_1 = math.log(pm / p_bar)
    log_rm_0 = math.log((1.0 - pm) / (1.0 - p_bar))

    llr = 0.0
    for d in bottom_degs:
        a = d * log_rp_1 + (m - d) * log_rp_0
        b = d * log_rm_1 + (m - d) * log_rm_0
        hi = a if a >= b else b
        lo = b if a >= b else a
        llr += hi + math.log(0.5 * (1.0 + math.exp(lo - hi)))
    return (1 if llr > 0.0 else 0), float(llr)


def estimate_bayes_2layer_hetero_optimal_acc(
    n_pts: int,
    p_bar: float = 0.40,
    delta: float | None = None,
    *,
    snr_scale: float = 16.0,
    n_mc: int = 2000,
    seed: int = 20270101,
) -> dict[str, float]:
    """High-precision Monte Carlo estimate of the exact Bayes-optimal accuracy for ``bayes_2layer_hetero``."""
    m = n_pts // 2
    eff_delta = default_bayes_hetero_delta(n_pts, p_bar=p_bar, snr_scale=snr_scale) if delta is None else float(delta)
    pp = p_bar + eff_delta
    pm = p_bar - eff_delta
    log_rp_1 = math.log(pp / p_bar)
    log_rp_0 = math.log((1.0 - pp) / (1.0 - p_bar))
    log_rm_1 = math.log(pm / p_bar)
    log_rm_0 = math.log((1.0 - pm) / (1.0 - p_bar))

    rng = random.Random(int(seed))
    # Build exact Binomial CDF tables for p_bar, pp, pm for fast O(1) pure-stdlib degree draws
    def _make_binom_cdf(p: float) -> list[float]:
        cdf: list[float] = []
        acc = 0.0
        for k in range(m + 1):
            acc += math.exp(_log_binom_pmf(k, m, p))
            cdf.append(acc)
        cdf[-1] = 1.0
        return cdf

    c0 = _make_binom_cdf(p_bar)
    cp = _make_binom_cdf(pp)
    cm = _make_binom_cdf(pm)

    correct = 0
    half = n_mc // 2
    for y in (0, 1):
        for _ in range(half):
            llr = 0.0
            for _u in range(m):
                if y == 0:
                    d = _bisect_cdf(c0, rng.random())
                else:
                    d = _bisect_cdf(cp if rng.random() < 0.5 else cm, rng.random())
                a = d * log_rp_1 + (m - d) * log_rp_0
                b = d * log_rm_1 + (m - d) * log_rm_0
                hi = a if a >= b else b
                lo = b if a >= b else a
                llr += hi + math.log(0.5 * (1.0 + math.exp(lo - hi)))
            pred = 1 if llr > 0.0 else 0
            if pred == y:
                correct += 1

    total = 2 * half
    acc = correct / float(total)
    se = math.sqrt(acc * (1.0 - acc) / float(total))
    return {
        "n_elements": float(n_pts),
        "p_bar": float(p_bar),
        "delta": float(eff_delta),
        "bayes_accuracy_est": acc,
        "bayes_accuracy_se": se,
        "n_mc": float(total),
    }


__all__ = [
    "ADS_CHI_GRID",
    "ALL_TRAIN_FAMILIES",
    "CausalOrderSample",
    "DEFAULT_SLAB_ASPECT",
    "DS_H_TAU_GRID",
    "EPISTEMIC_BANNER",
    "EPISTEMIC_CODE",
    "FORBIDDEN_MODEL_INPUT_FIELDS",
    "FORBIDDEN_SMOOTH_DENSITY_FAKE_NAMES",
    "KERNEL_AUTHORITY",
    "LAYERED_K_VALUES",
    "MAX_MATCHED_F2_TOL",
    "MAX_MATCHED_F2_TOL_LARGE_N",
    "MAX_MATCHED_F2_TOL_SMALL_N",
    "MAX_PAIRED_F2_RESAMPLE_RETRIES",
    "MIN_MATCHED_LATTICE_JITTER",
    "ModelInputOrder",
    "NON_SPACETIME_TRAIN_FAMILIES",
    "ORDER_SEED_DOMAIN",
    "OrderValidationError",
    "PAIRED_F2_MAX",
    "PAIRED_F2_MIN",
    "PERTURBED_Q_DEL_CHOICES",
    "SCHEMA_R8_ORDER_WORLD",
    "SLAB_ASPECT_CHOICES",
    "SPACETIME_FAMILIES",
    "TRAIN_DIMS",
    "TRAIN_REGIONS",
    "TRAIN_SIZES",
    "adj_to_bitsets",
    "assert_model_input_stripped",
    "assert_trap1_matched_comparison",
    "assert_trap1_paired_families",
    "assert_valid_family_label",
    "assert_valid_strict_poset",
    "audit_f2_distribution_separability",
    "bayes_2layer_density_exact_metrics",
    "bayes_2layer_density_predict",
    "bayes_2layer_hetero_llr",
    "bitsets_to_adj_list",
    "bitsets_to_numpy",
    "bitsets_to_torch",
    "calibrate_lattice_alpha",
    "calibrate_layered_edge_prob",
    "calibrate_percolation_prob",
    "calibrate_perturbed_params",
    "clear_order_calibration_caches",
    "compute_order_invariants",
    "coords_to_causal_adj",
    "default_bayes_hetero_delta",
    "derive_world_seed",
    "desitter_diamond_volume",
    "estimate_bayes_2layer_hetero_optimal_acc",
    "f2_myrheim_meyer",
    "flat_diamond_volume",
    "generate_bayes_2layer_density_sample",
    "generate_bayes_2layer_hetero_sample",
    "generate_lattice_order",
    "generate_layered_order",
    "generate_perturbed_sprinkling_order",
    "generate_spacetime_order",
    "generate_stratified_matched_batch",
    "generate_training_world",
    "generate_transitive_percolation_order",
    "hasse_links",
    "hasse_links_bitsets",
    "invert_desitter_nd_time_cdf",
    "invert_myrheim_meyer_dim",
    "iter_balanced_training_batch",
    "layered_expected_f2",
    "matched_flat_diamond_length_nd",
    "sample_ads_coords",
    "sample_desitter_coords",
    "sample_flat_coords",
    "to_adj_matrix",
    "to_model_input",
    "transitive_closure_dag_bitsets",
    "transitive_closure_dag_numpy",
    "transitive_closure_dag_torch",
    "transitive_percolation_expected_f2",
    "unit_ball_volume",
    "validate_no_order_leak",
]
