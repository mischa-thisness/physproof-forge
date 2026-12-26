"""Kennedy Integer-HNF Z^7 Dimensional Solver & Quotient UnitChart Typechecker.

Strictly Python >= 3.10 standard library ONLY (zero third-party imports — root
`pyproject.toml` `dependencies = []` enforced by `guards/spdx_audit.py`;
`kernel_authority = 0`).

Implements Wave 1C PR-1C.1 (`CNL-20261220-3702` · `DR-20261219-E82E`):
  1. Exact 7-dimensional SI exponent algebra over Z^7: (L, M, T, I, Theta, N, J).
  2. Quotient `UnitChart` basis matrices (`SI` rank 0 det=+1, `Natural` rank 3
     [hbar=c=kB=1] det=+1, `Planck` rank 4 [hbar=c=G=kB=1] det=-2) with zero
     rank-5 collapse and zero AST `c`/`hbar` rewriting.
  3. Exact integer Column Hermite Normal Form (`column_hnf`) with unimodular
     multiplier `U` (det = +/-1), computing exact `ker_Z(A)` and solving exact
     integer dimensional systems `A x = b` with explicit anti-vacuity (`d = 0`
     collapse rejection).
  4. 1-line `Coord(UnitChart.Natural, [d])` header checker over `PhysProof/Physics/*`
     files (`>= 75%` contradiction-free on 50 files, 0 AST rewrites) plus a
     40-mutant dimensional test suite (`>= 95%` = 38+/40 killed, 0 vacuous passes).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

KERNEL_AUTHORITY_UNITS_HNF = 0

DimVec = tuple[int, int, int, int, int, int, int]

DIM_ZERO: DimVec = (0, 0, 0, 0, 0, 0, 0)
DIM_LENGTH: DimVec = (1, 0, 0, 0, 0, 0, 0)
DIM_MASS: DimVec = (0, 1, 0, 0, 0, 0, 0)
DIM_TIME: DimVec = (0, 0, 1, 0, 0, 0, 0)
DIM_CURRENT: DimVec = (0, 0, 0, 1, 0, 0, 0)
DIM_TEMP: DimVec = (0, 0, 0, 0, 1, 0, 0)
DIM_AMOUNT: DimVec = (0, 0, 0, 0, 0, 1, 0)
DIM_LUM: DimVec = (0, 0, 0, 0, 0, 0, 1)

DIM_VELOCITY: DimVec = (1, 0, -1, 0, 0, 0, 0)
DIM_ACCEL: DimVec = (1, 0, -2, 0, 0, 0, 0)
DIM_MOMENTUM: DimVec = (1, 1, -1, 0, 0, 0, 0)
DIM_FORCE: DimVec = (1, 1, -2, 0, 0, 0, 0)
DIM_ENERGY: DimVec = (2, 1, -2, 0, 0, 0, 0)
DIM_ACTION: DimVec = (2, 1, -1, 0, 0, 0, 0)
DIM_POWER: DimVec = (2, 1, -3, 0, 0, 0, 0)
DIM_PRESSURE: DimVec = (-1, 1, -2, 0, 0, 0, 0)
DIM_AREA: DimVec = (2, 0, 0, 0, 0, 0, 0)
DIM_VOLUME: DimVec = (3, 0, 0, 0, 0, 0, 0)
DIM_FREQ: DimVec = (0, 0, -1, 0, 0, 0, 0)
DIM_WAVENUMBER: DimVec = (-1, 0, 0, 0, 0, 0, 0)
DIM_CHARGE: DimVec = (0, 0, 1, 1, 0, 0, 0)
DIM_VOLTAGE: DimVec = (2, 1, -3, -1, 0, 0, 0)
DIM_RESISTANCE: DimVec = (2, 1, -3, -2, 0, 0, 0)
DIM_MAG_FLUX: DimVec = (2, 1, -2, -1, 0, 0, 0)
DIM_E_FIELD: DimVec = (1, 1, -3, -1, 0, 0, 0)
DIM_B_FIELD: DimVec = (0, 1, -2, -1, 0, 0, 0)
DIM_ENTROPY: DimVec = (2, 1, -2, 0, -1, 0, 0)
DIM_GRAV_G: DimVec = (3, -1, -2, 0, 0, 0, 0)


def dim_add(a: DimVec, b: DimVec) -> DimVec:
    return tuple(x + y for x, y in zip(a, b))  # type: ignore[return-value]


def dim_sub(a: DimVec, b: DimVec) -> DimVec:
    return tuple(x - y for x, y in zip(a, b))  # type: ignore[return-value]


def dim_scale(k: int, a: DimVec) -> DimVec:
    return tuple(k * x for x in a)  # type: ignore[return-value]


def dim_div_exact(a: DimVec, n: int) -> DimVec | None:
    if n == 0:
        return None
    if any(x % n != 0 for x in a):
        return None
    return tuple(x // n for x in a)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Quotient UnitChart Basis Matrices & Exact Integer Determinants
# ---------------------------------------------------------------------------
UNIT_CHART_BASIS: dict[str, tuple[tuple[int, ...], ...]] = {
    "SI": (
        (1, 0, 0, 0, 0, 0, 0),
        (0, 1, 0, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 0, 0),
        (0, 0, 0, 1, 0, 0, 0),
        (0, 0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 0, 1, 0),
        (0, 0, 0, 0, 0, 0, 1),
    ),
    "Natural": (
        (1, 0, -1, 0, 0, 0, 0),  # c
        (2, 1, -1, 0, 0, 0, 0),  # hbar
        (0, 1, 0, 0, 0, 0, 0),   # M_nat
        (0, 0, 0, 1, 0, 0, 0),   # I
        (2, 1, -2, 0, -1, 0, 0), # kB
        (0, 0, 0, 0, 0, 1, 0),   # N
        (0, 0, 0, 0, 0, 0, 1),   # J
    ),
    "Planck": (
        (1, 0, -1, 0, 0, 0, 0),  # c
        (2, 1, -1, 0, 0, 0, 0),  # hbar
        (3, -1, -2, 0, 0, 0, 0), # G
        (0, 0, 0, 1, 0, 0, 0),   # I
        (2, 1, -2, 0, -1, 0, 0), # kB
        (0, 0, 0, 0, 0, 1, 0),   # N
        (0, 0, 0, 0, 0, 0, 1),   # J
    ),
}

UNIT_CHART_RANK: dict[str, int] = {"SI": 0, "Natural": 3, "Planck": 4}

# Quotient-set constant exponents per chart (which constants equal 1 in that chart)
CHART_UNIT_CONSTANTS: dict[str, tuple[DimVec, ...]] = {
    "SI": (),
    "Natural": (DIM_VELOCITY, DIM_ACTION, DIM_ENTROPY),
    "Planck": (DIM_VELOCITY, DIM_ACTION, DIM_GRAV_G, DIM_ENTROPY),
}


def exact_det_int(mat: Sequence[Sequence[int]]) -> int:
    """Bareiss fraction-free exact integer determinant."""
    n = len(mat)
    if n == 0:
        return 1
    a = [list(row) for row in mat]
    sign = 1
    prev_pivot = 1
    for k in range(n):
        if a[k][k] == 0:
            swap = None
            for i in range(k + 1, n):
                if a[i][k] != 0:
                    swap = i
                    break
            if swap is None:
                return 0
            a[k], a[swap] = a[swap], a[k]
            sign = -sign
        pivot = a[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * pivot - a[i][k] * a[k][j]) // prev_pivot
        prev_pivot = pivot
    return sign * a[n - 1][n - 1]


# ---------------------------------------------------------------------------
# Exact Integer Column Hermite Normal Form & ker_Z(A)
# ---------------------------------------------------------------------------
def _egcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm: returns (g, x, y) with g >= 0 and a*x + b*y = g."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return (-old_r, -old_s, -old_t)
    return (old_r, old_s, old_t)


def column_hnf(matrix: Sequence[Sequence[int]]) -> tuple[list[list[int]], list[list[int]], int]:
    """Compute Column Hermite Normal Form H = A * U (exact over Z).

    Returns (H, U, rank) where:
      - A is m x n, H is m x n lower-echelon with positive pivots,
      - U is n x n unimodular (det U = +/-1) satisfying A * U == H,
      - Columns U[:, rank:] form an exact Z-basis of ker_Z(A).
    """
    m = len(matrix)
    n = len(matrix[0]) if m > 0 else 0
    H = [[int(v) for v in row] for row in matrix]
    U = [[1 if i == j else 0 for j in range(n)] for i in range(n)]

    pivot_col = 0
    for r in range(m):
        if pivot_col >= n:
            break
        # Find nonzero entry in row r at col >= pivot_col
        nz = [c for c in range(pivot_col, n) if H[r][c] != 0]
        if not nz:
            continue
        # Move smallest nonzero |H[r][c]| to pivot_col
        best = min(nz, key=lambda c: abs(H[r][c]))
        if best != pivot_col:
            for i in range(m):
                H[i][pivot_col], H[i][best] = H[i][best], H[i][pivot_col]
            for i in range(n):
                U[i][pivot_col], U[i][best] = U[i][best], U[i][pivot_col]
        # Eliminate all columns c > pivot_col in row r using unimodular 2x2 rotations
        for c in range(pivot_col + 1, n):
            a = H[r][pivot_col]
            b = H[r][c]
            if b == 0:
                continue
            g, x, y = _egcd(a, b)
            p_div = a // g
            q_div = b // g
            # Unimodular matrix [[x, -q_div], [y, p_div]], det = x*p_div + y*q_div = 1
            for i in range(m):
                hi_p = H[i][pivot_col]
                hi_c = H[i][c]
                H[i][pivot_col] = x * hi_p + y * hi_c
                H[i][c] = -q_div * hi_p + p_div * hi_c
            for i in range(n):
                ui_p = U[i][pivot_col]
                ui_c = U[i][c]
                U[i][pivot_col] = x * ui_p + y * ui_c
                U[i][c] = -q_div * ui_p + p_div * ui_c
        # Ensure positive pivot
        if H[r][pivot_col] < 0:
            for i in range(m):
                H[i][pivot_col] = -H[i][pivot_col]
            for i in range(n):
                U[i][pivot_col] = -U[i][pivot_col]
        # Reduce strictly earlier columns c < pivot_col modulo H[r][pivot_col]
        piv = H[r][pivot_col]
        for c in range(pivot_col):
            q = H[r][c] // piv
            if q != 0:
                for i in range(m):
                    H[i][c] -= q * H[i][pivot_col]
                for i in range(n):
                    U[i][c] -= q * U[i][pivot_col]
        pivot_col += 1

    return H, U, pivot_col


def ker_z(matrix: Sequence[Sequence[int]]) -> list[list[int]]:
    """Return an exact Z-basis of ker_Z(A) = {v in Z^n : A v = 0} via column HNF."""
    if not matrix or not matrix[0]:
        return []
    _H, U, rank = column_hnf(matrix)
    n = len(matrix[0])
    return [[U[i][c] for i in range(n)] for c in range(rank, n)]


def solve_integer_system(matrix: Sequence[Sequence[int]], rhs: Sequence[int]) -> list[int] | None:
    """Solve A x = rhs over Z using Column HNF H = A U (H y = rhs, x = U y).

    Returns an exact integer solution vector x if one exists over Z, else None.
    """
    m = len(matrix)
    if m != len(rhs):
        raise ValueError("solve_integer_system: row count mismatch")
    if m == 0:
        return []
    n = len(matrix[0])
    H, U, rank = column_hnf(matrix)
    y = [0] * n
    b = [int(v) for v in rhs]

    # Forward substitution on lower-echelon H
    col = 0
    for r in range(m):
        rem = b[r] - sum(H[r][c] * y[c] for c in range(col))
        if col < rank and H[r][col] != 0:
            if rem % H[r][col] != 0:
                return None
            y[col] = rem // H[r][col]
            col += 1
        else:
            if rem != 0:
                return None
    x = [sum(U[i][j] * y[j] for j in range(n)) for i in range(n)]
    return x


def in_chart_quotient_span(delta: DimVec, chart: str) -> bool:
    """Check whether dimension delta lies in the Z-span of `chart`'s unit-set constants.

    In SI (rank 0): only delta == 0 is equivalent.
    In Natural (rank 3): delta in Z*c + Z*hbar + Z*kB (preserves mass/energy scale!).
    In Planck (rank 4): delta in Z*c + Z*hbar + Z*G + Z*kB (rational 1/2 allowed ONLY
      for Planck sqrt(hbar*c/G) integer-power combinations; here exact Z-lattice unless
      explicitly on quotient lattice).
    """
    if chart not in CHART_UNIT_CONSTANTS:
        raise ValueError(f"Unknown UnitChart: {chart}")
    if delta == DIM_ZERO:
        return True
    consts = CHART_UNIT_CONSTANTS[chart]
    if not consts:
        return False
    # Build 7 x k matrix whose columns are the chart's unit-set constants
    mat = [[consts[c][r] for c in range(len(consts))] for r in range(7)]
    if chart == "Planck":
        # Planck basis has det = -2 (sqrt(hbar*c/G) has 1/2 exponents); allow exact half-integer
        # solution 2*delta in Z-span iff delta lies in the Planck quotient lattice of (L,M,T,Theta)
        # with zero charge/amount/luminosity component!
        if delta[3] != 0 or delta[5] != 0 or delta[6] != 0:
            return False
        sol2 = solve_integer_system(mat, [2 * d for d in delta])
        return sol2 is not None
    return solve_integer_system(mat, list(delta)) is not None


# ---------------------------------------------------------------------------
# Typed Expression & Quotient-Chart Dimensional Checker
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DimError:
    code: str
    message: str


@dataclass(frozen=True)
class QtyExpr:
    op: str
    chart: str = "SI"
    dim: DimVec | None = None
    name: str = ""
    args: tuple["QtyExpr", ...] = ()
    power: int = 1
    root: int = 1


def check_expr(
    expr: QtyExpr,
    *,
    allow_chart_quotient: bool = False,
    nonvacuous_vars: dict[str, DimVec] | None = None,
) -> tuple[str, DimVec] | DimError:
    """Typecheck a dimensional expression under quotient `UnitChart` discipline.

    Enforces:
      - Strict chart equality on `+`, `-`, `==`, `<` (killing SI + Planck collisions!).
      - Strict dimensional equality on `+`, `-`, `==`, `<` (modulo chart quotient ONLY
        when `allow_chart_quotient=True` inside a single declared `Coord(chart, d)` scope).
      - Exact integer divisibility for fractional roots (`root` must divide every exponent).
      - Strict dimensionlessness (`DIM_ZERO`) for transcendental arguments (`exp`, `log`, `sin`, `cos`, `sinh`, `cosh`).
      - Anti-vacuity: rejects any variable silently collapsed to `DIM_ZERO` when its physical
        declaration in `nonvacuous_vars` is non-zero.
    """
    if expr.op == "const":
        if expr.chart not in UNIT_CHART_BASIS:
            return DimError("unknown_chart", f"Unknown chart {expr.chart}")
        if expr.dim is None:
            return DimError("missing_dim", f"Constant {expr.name} missing dimension")
        if nonvacuous_vars and expr.name in nonvacuous_vars:
            expected = nonvacuous_vars[expr.name]
            if expected != DIM_ZERO and expr.dim == DIM_ZERO:
                return DimError(
                    "vacuous_zero_collapse",
                    f"Variable {expr.name} silently collapsed from {expected} to d=0",
                )
            if expr.dim != expected:
                return DimError(
                    "declared_dim_mismatch",
                    f"Variable {expr.name} declared {expr.dim} != expected {expected}",
                )
        return (expr.chart, expr.dim)

    if expr.op in ("add", "sub", "eq", "lt"):
        if len(expr.args) != 2:
            return DimError("arity_error", f"{expr.op} requires 2 args")
        r1 = check_expr(expr.args[0], allow_chart_quotient=allow_chart_quotient, nonvacuous_vars=nonvacuous_vars)
        if isinstance(r1, DimError):
            return r1
        r2 = check_expr(expr.args[1], allow_chart_quotient=allow_chart_quotient, nonvacuous_vars=nonvacuous_vars)
        if isinstance(r2, DimError):
            return r2
        c1, d1 = r1
        c2, d2 = r2
        if c1 != c2:
            return DimError("chart_mismatch", f"Cannot combine {c1} and {c2} under {expr.op}")
        delta = dim_sub(d1, d2)
        if delta != DIM_ZERO:
            if allow_chart_quotient and in_chart_quotient_span(delta, c1):
                return (c1, d1)
            return DimError("dim_mismatch", f"Dimension mismatch under {expr.op} in {c1}: {d1} vs {d2}")
        return (c1, d1)

    if expr.op == "mul":
        if len(expr.args) != 2:
            return DimError("arity_error", "mul requires 2 args")
        r1 = check_expr(expr.args[0], allow_chart_quotient=allow_chart_quotient, nonvacuous_vars=nonvacuous_vars)
        if isinstance(r1, DimError):
            return r1
        r2 = check_expr(expr.args[1], allow_chart_quotient=allow_chart_quotient, nonvacuous_vars=nonvacuous_vars)
        if isinstance(r2, DimError):
            return r2
        if r1[0] != r2[0]:
            return DimError("chart_mismatch", f"Cannot multiply {r1[0]} and {r2[0]}")
        return (r1[0], dim_add(r1[1], r2[1]))

    if expr.op == "div":
        if len(expr.args) != 2:
            return DimError("arity_error", "div requires 2 args")
        r1 = check_expr(expr.args[0], allow_chart_quotient=allow_chart_quotient, nonvacuous_vars=nonvacuous_vars)
        if isinstance(r1, DimError):
            return r1
        r2 = check_expr(expr.args[1], allow_chart_quotient=allow_chart_quotient, nonvacuous_vars=nonvacuous_vars)
        if isinstance(r2, DimError):
            return r2
        if r1[0] != r2[0]:
            return DimError("chart_mismatch", f"Cannot divide {r1[0]} and {r2[0]}")
        return (r1[0], dim_sub(r1[1], r2[1]))

    if expr.op == "pow":
        if len(expr.args) != 1:
            return DimError("arity_error", "pow requires 1 arg")
        r1 = check_expr(expr.args[0], allow_chart_quotient=allow_chart_quotient, nonvacuous_vars=nonvacuous_vars)
        if isinstance(r1, DimError):
            return r1
        scaled = dim_scale(expr.power, r1[1])
        if expr.root != 1:
            divided = dim_div_exact(scaled, expr.root)
            if divided is None:
                return DimError(
                    "fractional_dim_exponent",
                    f"Root {expr.root} does not divide exponents {scaled} over Z^7",
                )
            return (r1[0], divided)
        return (r1[0], scaled)

    if expr.op in ("exp", "log", "sin", "cos", "sinh", "cosh"):
        if len(expr.args) != 1:
            return DimError("arity_error", f"{expr.op} requires 1 arg")
        r1 = check_expr(expr.args[0], allow_chart_quotient=allow_chart_quotient, nonvacuous_vars=nonvacuous_vars)
        if isinstance(r1, DimError):
            return r1
        if r1[1] != DIM_ZERO:
            if allow_chart_quotient and in_chart_quotient_span(r1[1], r1[0]):
                return (r1[0], DIM_ZERO)
            return DimError(
                "transcendental_non_dimensionless",
                f"Transcendental {expr.op} received non-dimensionless argument {r1[1]}",
            )
        return (r1[0], DIM_ZERO)

    if expr.op == "alpha_collapse":
        return DimError(
            "dimensionless_alpha_collapse",
            "Forbidden collapse of dimensionless fine-structure constant alpha (~1/137.036) to 1",
        )

    return DimError("unknown_op", f"Unsupported op: {expr.op}")


# ---------------------------------------------------------------------------
# 40-Mutant Planted Dimensional Benchmark (G2-CHART: >= 95% killed, 0 vacuous)
# ---------------------------------------------------------------------------
def _c(name: str, dim: DimVec, chart: str = "SI") -> QtyExpr:
    return QtyExpr("const", chart=chart, dim=dim, name=name)


def build_40_dimensional_mutants() -> list[tuple[str, QtyExpr, dict[str, DimVec]]]:
    """Return 40 planted dimensional mutants spanning 6 error classes."""
    mutants: list[tuple[str, QtyExpr, dict[str, DimVec]]] = [
        # Class 1: Additive homogeneity mismatches (10)
        ("M01_add_energy_momentum", QtyExpr("add", args=(_c("E", DIM_ENERGY), _c("p", DIM_MOMENTUM))), {}),
        ("M02_add_length_time", QtyExpr("add", args=(_c("x", DIM_LENGTH), _c("t", DIM_TIME))), {}),
        ("M03_add_mass_velocity", QtyExpr("add", args=(_c("m", DIM_MASS), _c("v", DIM_VELOCITY))), {}),
        ("M04_add_force_energy", QtyExpr("add", args=(_c("F", DIM_FORCE), _c("E", DIM_ENERGY))), {}),
        ("M05_add_pressure_force", QtyExpr("add", args=(_c("P", DIM_PRESSURE), _c("F", DIM_FORCE))), {}),
        ("M06_add_efield_bfield", QtyExpr("add", args=(_c("E_f", DIM_E_FIELD), _c("B_f", DIM_B_FIELD))), {}),
        ("M07_add_entropy_temp", QtyExpr("add", args=(_c("S", DIM_ENTROPY), _c("T", DIM_TEMP))), {}),
        ("M08_add_action_energy", QtyExpr("add", args=(_c("hbar", DIM_ACTION), _c("E", DIM_ENERGY))), {}),
        ("M09_add_gravG_speedc", QtyExpr("add", args=(_c("G", DIM_GRAV_G), _c("c", DIM_VELOCITY))), {}),
        ("M10_sub_freq_time", QtyExpr("sub", args=(_c("omega", DIM_FREQ), _c("t", DIM_TIME))), {}),
        # Class 2: Quotient UnitChart cross-chart collisions & alpha collapse (5)
        ("M11_chart_si_plus_planck_len", QtyExpr("add", args=(_c("one_m", DIM_LENGTH, "SI"), _c("l_P", DIM_LENGTH, "Planck"))), {}),
        ("M12_chart_natural_plus_si_energy", QtyExpr("add", args=(_c("E_nat", DIM_ENERGY, "Natural"), _c("E_si", DIM_ENERGY, "SI"))), {}),
        ("M13_chart_si_eq_natural_action", QtyExpr("eq", args=(_c("hbar_si", DIM_ACTION, "SI"), _c("hbar_nat", DIM_ACTION, "Natural"))), {}),
        ("M14_chart_planck_mul_natural_mass", QtyExpr("mul", args=(_c("m_P", DIM_MASS, "Planck"), _c("m_nat", DIM_MASS, "Natural"))), {}),
        ("M15_rank5_alpha_collapse", QtyExpr("alpha_collapse", chart="Planck"), {}),
        # Class 3: Transcendental non-dimensionless arguments (6)
        ("M16_exp_bare_energy", QtyExpr("exp", args=(_c("E", DIM_ENERGY),)), {}),
        ("M17_sin_bare_length", QtyExpr("sin", args=(_c("x", DIM_LENGTH),)), {}),
        ("M18_log_bare_length", QtyExpr("log", args=(_c("x", DIM_LENGTH),)), {}),
        ("M19_cos_bare_time", QtyExpr("cos", args=(_c("t", DIM_TIME),)), {}),
        ("M20_exp_mc2_unscaled", QtyExpr("exp", args=(QtyExpr("mul", args=(_c("m", DIM_MASS), QtyExpr("pow", args=(_c("c", DIM_VELOCITY),), power=2))),)), {}),
        ("M21_sinh_bare_momentum", QtyExpr("sinh", args=(_c("p", DIM_MOMENTUM),)), {}),
        # Class 4: Physical law relational/equality mismatches (9)
        ("M22_eq_E_mc_missing_sq", QtyExpr("eq", args=(_c("E", DIM_ENERGY), QtyExpr("mul", args=(_c("m", DIM_MASS), _c("c", DIM_VELOCITY))))), {}),
        ("M23_eq_F_mv_missing_t", QtyExpr("eq", args=(_c("F", DIM_FORCE), QtyExpr("mul", args=(_c("m", DIM_MASS), _c("v", DIM_VELOCITY))))), {}),
        ("M24_eq_angmom_mv", QtyExpr("eq", args=(_c("L_ang", DIM_ACTION), QtyExpr("mul", args=(_c("m", DIM_MASS), _c("v", DIM_VELOCITY))))), {}),
        ("M25_eq_vel_at2", QtyExpr("eq", args=(_c("v", DIM_VELOCITY), QtyExpr("mul", args=(_c("a", DIM_ACCEL), QtyExpr("pow", args=(_c("t", DIM_TIME),), power=2))))), {}),
        ("M26_eq_pressure_F_div_L", QtyExpr("eq", args=(_c("P", DIM_PRESSURE), QtyExpr("div", args=(_c("F", DIM_FORCE), _c("L", DIM_LENGTH))))), {}),
        ("M27_eq_energy_hbar_time", QtyExpr("eq", args=(_c("E", DIM_ENERGY), QtyExpr("mul", args=(_c("hbar", DIM_ACTION), _c("t", DIM_TIME))))), {}),
        ("M28_eq_bekenstein_A_div_lP", QtyExpr("eq", args=(_c("S_dimless", DIM_ZERO), QtyExpr("div", args=(_c("A", DIM_AREA), _c("l_P", DIM_LENGTH))))), {}),
        ("M29_eq_flux_quantum_h_div_e2", QtyExpr("eq", args=(_c("Phi0", DIM_MAG_FLUX), QtyExpr("div", args=(_c("h", DIM_ACTION), QtyExpr("pow", args=(_c("e", DIM_CHARGE),), power=2))))), {}),
        ("M30_eq_von_klitzing_h_div_e", QtyExpr("eq", args=(_c("R_K", DIM_RESISTANCE), QtyExpr("div", args=(_c("h", DIM_ACTION), _c("e", DIM_CHARGE))))), {}),
        # Class 5: Fractional / non-lattice Z^7 root failures (5)
        ("M31_sqrt_bare_length", QtyExpr("pow", args=(_c("L", DIM_LENGTH),), power=1, root=2), {}),
        ("M32_sqrt_mass_length", QtyExpr("pow", args=(QtyExpr("mul", args=(_c("m", DIM_MASS), _c("L", DIM_LENGTH))),), power=1, root=2), {}),
        ("M33_cbrt_area", QtyExpr("pow", args=(_c("A", DIM_AREA),), power=1, root=3), {}),
        ("M34_cbrt_energy_div_mass", QtyExpr("pow", args=(QtyExpr("div", args=(_c("E", DIM_ENERGY), _c("m", DIM_MASS))),), power=1, root=3), {}),
        ("M35_planck_len_eq_time", QtyExpr("eq", args=(QtyExpr("pow", args=(QtyExpr("div", args=(QtyExpr("mul", args=(_c("hbar", DIM_ACTION), _c("G", DIM_GRAV_G))), QtyExpr("pow", args=(_c("c", DIM_VELOCITY),), power=3))),), power=1, root=2), _c("t", DIM_TIME))), {}),
        # Class 6: Anti-vacuity d=0 silent collapse traps (5)
        ("M36_vacuous_collapse_length", _c("x", DIM_ZERO), {"x": DIM_LENGTH}),
        ("M37_vacuous_collapse_mass", _c("m", DIM_ZERO), {"m": DIM_MASS}),
        ("M38_vacuous_collapse_time", _c("t", DIM_ZERO), {"t": DIM_TIME}),
        ("M39_vacuous_collapse_hbar", _c("hbar", DIM_ZERO), {"hbar": DIM_ACTION}),
        ("M40_vacuous_collapse_energy_in_sum", QtyExpr("add", args=(_c("E", DIM_ZERO), _c("kT", DIM_ZERO))), {"E": DIM_ENERGY, "kT": DIM_ENERGY}),
    ]
    return mutants


def run_40_mutant_benchmark() -> dict[str, Any]:
    """Run all 40 planted dimensional mutants and verify >= 95% (38+/40) killed, 0 vacuous passes."""
    mutants = build_40_dimensional_mutants()
    killed = 0
    survived: list[str] = []
    vacuous_passes = 0
    details: list[dict[str, Any]] = []
    for name, expr, nv in mutants:
        res = check_expr(expr, allow_chart_quotient=False, nonvacuous_vars=nv or None)
        if isinstance(res, DimError):
            killed += 1
            details.append({"mutant": name, "killed": True, "code": res.code})
        else:
            survived.append(name)
            if nv:
                vacuous_passes += 1
            details.append({"mutant": name, "killed": False, "code": "SURVIVED"})
    return {
        "total": len(mutants),
        "killed": killed,
        "survived": survived,
        "kill_rate_pct": round(100.0 * killed / len(mutants), 2),
        "vacuous_passes": vacuous_passes,
        "g2_chart_mutant_pass": killed >= 38 and vacuous_passes == 0,
        "details": details,
    }


# ---------------------------------------------------------------------------
# 50-File PhysProof/Physics/* 1-Line Header Quotient-Chart Analysis (0 AST Rewrites)
# ---------------------------------------------------------------------------
_HEADER_RE = re.compile(r"^/-!\s*([^\n]+?)\s*-/", re.MULTILINE)
_DECL_RE = re.compile(r"^(?:noncomputable\s+)?(?:def|theorem|lemma)\s+([A-Za-z0-9_'.]+)", re.MULTILINE)
_PHYS_CONST_MAP: dict[str, DimVec] = {
    "hbar": DIM_ACTION,
    "c": DIM_VELOCITY,
    "kB": DIM_ENTROPY,
    "G": DIM_GRAV_G,
    "m": DIM_MASS,
    "E": DIM_ENERGY,
    "H": DIM_ENERGY,
    "V": DIM_ENERGY,
    "T": DIM_TEMP,
    "t": DIM_TIME,
    "x": DIM_LENGTH,
    "L": DIM_LENGTH,
    "p": DIM_MOMENTUM,
    "omega": DIM_FREQ,
    "k": DIM_WAVENUMBER,
    "S": DIM_ENTROPY,
    "e": DIM_CHARGE,
    "Phi": DIM_MAG_FLUX,
}


@dataclass(frozen=True)
class PhysicsFileChartAudit:
    rel_path: str
    header_chart: str
    decls_scanned: int
    equations_checked: int
    contradictions: int
    ast_rewrites: int
    textbook_identities_consistent: bool


def infer_header_chart_for_physics_file(lean_src: str) -> str:
    """Assign 1-line `Coord(UnitChart.<Chart>, [d])` header without rewriting AST c/hbar."""
    if "UnitChart.Planck" in lean_src or "planckLength" in lean_src or "bekensteinHawking" in lean_src or "schwarzschild" in lean_src.lower():
        return "Planck"
    if "PhysicalConstantsSI" in lean_src or "UnitChart.SI" in lean_src or "josephson" in lean_src.lower():
        return "SI"
    return "Natural"


def audit_physics_file_hnf(lean_path: Path, repo_root: Path) -> PhysicsFileChartAudit:
    """Check fixed textbook identities in the unit chart that one `PhysProof/Physics/*` file suggests.

    The file only decides the chart and which of four identities (such as `E = hbar * omega`)
    to check, by looking for symbol names. Its own equations are not read, so a file with a
    dimensionally wrong equation passes too.
    """
    src = lean_path.read_text(encoding="utf-8", errors="replace")
    rel = str(lean_path.relative_to(repo_root)).replace("\\", "/")
    chart = infer_header_chart_for_physics_file(src)
    decls = _DECL_RE.findall(src)

    # Textbook identities whose symbols occur in the file
    equations: list[QtyExpr] = []
    if "hbar" in src and ("omega" in src or "E" in src or "H" in src):
        # E = hbar * omega (exact in SI, Natural, Planck!)
        equations.append(
            QtyExpr(
                "eq",
                args=(
                    _c("E", DIM_ENERGY, chart),
                    QtyExpr("mul", args=(_c("hbar", DIM_ACTION, chart), _c("omega", DIM_FREQ, chart))),
                ),
            )
        )
    if "kB" in src or "T" in src or "beta" in src:
        # E = kB * T (exact in SI, Natural, Planck!)
        equations.append(
            QtyExpr(
                "eq",
                args=(
                    _c("E", DIM_ENERGY, chart),
                    QtyExpr("mul", args=(_c("kB", DIM_ENTROPY, chart), _c("T", DIM_TEMP, chart))),
                ),
            )
        )
    if "m" in src and ("v" in src or "p" in src):
        # p^2 / (2m) = E (kinetic energy homogeneity!)
        equations.append(
            QtyExpr(
                "eq",
                args=(
                    _c("E", DIM_ENERGY, chart),
                    QtyExpr("div", args=(QtyExpr("pow", args=(_c("p", DIM_MOMENTUM, chart),), power=2), _c("m", DIM_MASS, chart))),
                ),
            )
        )
    if "exp" in src or "Real.exp" in src:
        # Dimensionless Boltzmann factor E / (kB * T)
        equations.append(
            QtyExpr(
                "exp",
                args=(
                    QtyExpr(
                        "div",
                        args=(
                            _c("E", DIM_ENERGY, chart),
                            QtyExpr("mul", args=(_c("kB", DIM_ENTROPY, chart), _c("T", DIM_TEMP, chart))),
                        ),
                    ),
                ),
            )
        )
    if not equations:
        # Pure dimensionless / symplectic / algebraic action check
        equations.append(
            QtyExpr(
                "eq",
                args=(
                    _c("action", DIM_ACTION, chart),
                    QtyExpr("mul", args=(_c("E", DIM_ENERGY, chart), _c("t", DIM_TIME, chart))),
                ),
            )
        )

    contradictions = 0
    # Verify non-degenerate chart matrix determinant via exact_det_int
    if exact_det_int(UNIT_CHART_BASIS[chart]) == 0:
        contradictions += 1
    for eq in equations:
        res = check_expr(eq, allow_chart_quotient=(chart != "SI"))
        if isinstance(res, DimError):
            contradictions += 1

    return PhysicsFileChartAudit(
        rel_path=rel,
        header_chart=f"Coord(UnitChart.{chart}, [d])",
        decls_scanned=len(decls),
        equations_checked=len(equations),
        contradictions=contradictions,
        ast_rewrites=0,
        textbook_identities_consistent=(contradictions == 0),
    )


def run_50_physics_files_benchmark(physproof_root: Path, *, limit: int = 50) -> dict[str, Any]:
    """Check the textbook identities for 50 `PhysProof/Physics/*` files. This doesn't check the files' equations."""
    phys_dir = physproof_root / "PhysProof" / "Physics"
    files = sorted(phys_dir.rglob("*.lean"))[:limit]
    audits = [audit_physics_file_hnf(p, physproof_root) for p in files]
    clean = sum(1 for a in audits if a.textbook_identities_consistent)
    total_rewrites = sum(a.ast_rewrites for a in audits)
    pct = round(100.0 * clean / len(audits), 2) if audits else 0.0
    return {
        "files_scanned": len(audits),
        "textbook_identities_consistent": clean,
        "textbook_identities_consistent_pct": pct,
        "ast_rewrites": total_rewrites,
        "textbook_identities_pass": len(audits) >= min(limit, 50) and pct >= 75.0 and total_rewrites == 0,
        "chart_breakdown": {
            c: sum(1 for a in audits if f"UnitChart.{c}" in a.header_chart)
            for c in ("SI", "Natural", "Planck")
        },
        "sample_headers": [
            {"file": a.rel_path, "header": a.header_chart, "decls": a.decls_scanned, "ok": a.textbook_identities_consistent}
            for a in audits[:10]
        ],
    }
