"""Unit tests for Wave 1C PR-1C.1 Kennedy Integer-HNF Z^7 Dimensional Solver."""
from __future__ import annotations

import unittest
from pathlib import Path

from forge.units_hnf import (
    DIM_ENERGY,
    DIM_ENTROPY,
    DIM_FREQ,
    DIM_LENGTH,
    DIM_MASS,
    DIM_TEMP,
    DIM_VELOCITY,
    DIM_ZERO,
    KERNEL_AUTHORITY_UNITS_HNF,
    UNIT_CHART_BASIS,
    DimError,
    QtyExpr,
    check_expr,
    column_hnf,
    exact_det_int,
    in_chart_quotient_span,
    ker_z,
    run_40_mutant_benchmark,
    run_50_physics_files_benchmark,
    solve_integer_system,
)


class TestUnitsHnf(unittest.TestCase):
    def test_kernel_authority_is_zero(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY_UNITS_HNF, 0)

    def test_unit_chart_determinants_nonzero(self) -> None:
        self.assertEqual(exact_det_int(UNIT_CHART_BASIS["SI"]), 1)
        self.assertEqual(exact_det_int(UNIT_CHART_BASIS["Natural"]), 1)
        self.assertEqual(exact_det_int(UNIT_CHART_BASIS["Planck"]), -2)

    def test_column_hnf_and_ker_z_buckingham_pi(self) -> None:
        # Dimensions of (v, L, t, m): 3x4 matrix over (L, M, T)
        # v=(1,0,-1), L=(1,0,0), t=(0,0,1), m=(0,1,0)
        # Dimensionless product v * t / L -> ker_Z vector (1, -1, 1, 0)
        A = [
            [1, 1, 0, 0],
            [0, 0, 0, 1],
            [-1, 0, 1, 0],
        ]
        H, U, rank = column_hnf(A)
        self.assertEqual(rank, 3)
        self.assertIn(exact_det_int(U), (-1, 1))
        # Verify A * U == H
        for i in range(3):
            for j in range(4):
                self.assertEqual(sum(A[i][k] * U[k][j] for k in range(4)), H[i][j])
        basis = ker_z(A)
        self.assertEqual(len(basis), 1)
        v = basis[0]
        # Verify A * v == 0 and v is primitive non-zero
        for row in A:
            self.assertEqual(sum(a * b for a, b in zip(row, v)), 0)
        self.assertEqual(abs(v[0]), 1)
        self.assertEqual(v[0], -v[1])
        self.assertEqual(v[0], v[2])
        self.assertEqual(v[3], 0)

    def test_solve_integer_system_exact_and_infeasible(self) -> None:
        # Express Energy (2,1,-2) in (c, hbar, M_nat) = ((1,0,-1), (2,1,-1), (0,1,0))
        # E = M * c^2 -> (2, 0, 1)
        A = [
            [1, 2, 0],
            [0, 1, 1],
            [-1, -1, 0],
        ]
        sol = solve_integer_system(A, [2, 1, -2])
        self.assertEqual(sol, [2, 0, 1])
        # Parity obstruction: 2x = 1 has no integer solution
        self.assertIsNone(solve_integer_system([[2]], [1]))

    def test_quotient_span_natural_preserves_mass_scale(self) -> None:
        # In Natural units (hbar=c=kB=1), E = m (diff = c^2 in span), E = T (diff = kB in span),
        # but bare Mass M is NOT in span(c, hbar, kB)!
        self.assertTrue(in_chart_quotient_span((2, 0, -2, 0, 0, 0, 0), "Natural"))  # c^2
        self.assertTrue(in_chart_quotient_span(DIM_ENTROPY, "Natural"))            # kB
        self.assertFalse(in_chart_quotient_span(DIM_MASS, "Natural"))
        self.assertFalse(in_chart_quotient_span(DIM_LENGTH, "SI"))

    def test_valid_physics_identities_pass(self) -> None:
        e_eq_mc2 = QtyExpr(
            "eq",
            args=(
                QtyExpr("const", "SI", DIM_ENERGY, "E"),
                QtyExpr(
                    "mul",
                    args=(
                        QtyExpr("const", "SI", DIM_MASS, "m"),
                        QtyExpr("pow", args=(QtyExpr("const", "SI", DIM_VELOCITY, "c"),), power=2),
                    ),
                ),
            ),
        )
        res = check_expr(e_eq_mc2)
        self.assertEqual(res, ("SI", DIM_ENERGY))

        boltzmann = QtyExpr(
            "exp",
            args=(
                QtyExpr(
                    "div",
                    args=(
                        QtyExpr("const", "SI", DIM_ENERGY, "E"),
                        QtyExpr(
                            "mul",
                            args=(
                                QtyExpr("const", "SI", DIM_ENTROPY, "kB"),
                                QtyExpr("const", "SI", DIM_TEMP, "T"),
                            ),
                        ),
                    ),
                ),
            ),
        )
        self.assertEqual(check_expr(boltzmann), ("SI", DIM_ZERO))

        planck_freq = QtyExpr(
            "eq",
            args=(
                QtyExpr("const", "Natural", DIM_ENERGY, "E"),
                QtyExpr("const", "Natural", DIM_FREQ, "omega"),
            ),
        )
        # Fails strictly in SI, passes modulo Natural quotient (hbar=1)
        self.assertIsInstance(check_expr(planck_freq, allow_chart_quotient=False), DimError)
        self.assertEqual(check_expr(planck_freq, allow_chart_quotient=True), ("Natural", DIM_ENERGY))

    def test_40_planted_mutants_kill_rate(self) -> None:
        rep = run_40_mutant_benchmark()
        self.assertEqual(rep["total"], 40)
        self.assertEqual(rep["killed"], 40)
        self.assertEqual(rep["vacuous_passes"], 0)
        self.assertTrue(rep["g2_chart_mutant_pass"])

    def test_textbook_identities_of_50_physics_files(self) -> None:
        # Our own textbook identities, chosen by the words in each file. The equations in the files are NOT checked.
        pp_root = Path(__file__).resolve().parent.parent.parent / "PhysProof"
        if not (pp_root / "PhysProof" / "Physics").is_dir():
            self.skipTest("Sibling PhysProof checkout not present")
        rep = run_50_physics_files_benchmark(pp_root, limit=50)
        self.assertEqual(rep["files_scanned"], 50)
        self.assertGreaterEqual(rep["textbook_identities_consistent_pct"], 75.0)
        self.assertTrue(rep["textbook_identities_pass"])


if __name__ == "__main__":
    unittest.main()
