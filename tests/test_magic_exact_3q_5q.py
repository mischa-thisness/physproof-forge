"""Pure-stdlib unit tests for exact rational & Q(sqrt(d)) magic-state certificates (n = 1..5)."""
from __future__ import annotations

import copy
from fractions import Fraction
import json
from pathlib import Path
import unittest

from campaigns.magic_polytope_cert import (
    HEINRICH_GROSS_1807_10296_TABLES,
    HOWARD_CAMPBELL_1609_07488_TABLES,
    MAGIC_STATE_CATALOG,
    build_exact_cert_1q_h,
    build_exact_cert_1q_t,
    build_exact_cert_2q_cs,
    build_exact_state_target,
    compare_against_heinrich_gross,
    verify_exact_magic_bundle,
    verify_exact_magic_certificate,
)
from campaigns.magic_polytope_solver import (
    detect_target_pauli_symmetries,
    exact_rational_solve_crt,
    select_independent_columns_mod_p,
    wang_rational_reconstruct,
)
from guards.magic_farkas_guard import (
    KERNEL_AUTHORITY,
    SCHEMA_MAGIC_EXACT_BUNDLE,
    SCHEMA_MAGIC_EXACT_CERT,
    MagicFarkasGuardError,
    QuadRat,
    exact_dual_max_over_stabilizers,
    expand_stabilizer_generators,
    expected_lagrangian_count,
    expected_stabilizer_count,
    iter_lagrangian_subspaces,
    stabilizer_states_by_gates,
    validate_exact_magic_bundle,
    verify_exact_rom_certificate,
)


def _valid_exact_bundle() -> dict:
    certs = [
        build_exact_cert_1q_h(),
        build_exact_cert_1q_t(),
        build_exact_cert_2q_cs(),
    ]
    return {
        "schema": SCHEMA_MAGIC_EXACT_BUNDLE,
        "kernel_authority": KERNEL_AUTHORITY,
        "compute_cu": 0.0,
        "certified_count": len(certs),
        "exact_zero_gap_count": len(certs),
        "certificates": certs,
    }


class TestExactStabilizerEnumerationAndQuadRat(unittest.TestCase):
    def test_lagrangian_counts_match_closed_form_and_hg_table1(self) -> None:
        self.assertEqual([expected_lagrangian_count(n) for n in range(1, 6)], [3, 15, 135, 2295, 75735])
        for n in range(1, 6):
            self.assertEqual(
                expected_stabilizer_count(n),
                HEINRICH_GROSS_1807_10296_TABLES["stab_counts"][n],
            )
        for n in (1, 2, 3, 4):
            subspaces = list(iter_lagrangian_subspaces(n))
            self.assertEqual(len(subspaces), expected_lagrangian_count(n))

    def test_rref_enumerator_matches_clifford_gate_bfs_for_n1_to_n3(self) -> None:
        # Independent cross-check: Dehaene-De Moor RREF bijection == H/S/CNOT gate BFS!
        for n in (1, 2, 3):
            dim = 1 << (2 * n)
            size = 1 << n
            rref_states: set[tuple[int, ...]] = set()
            for p_indices, c_signs in iter_lagrangian_subspaces(n):
                for sign_mask in range(size):
                    vec = [0] * dim
                    for m in range(size):
                        s = -c_signs[m] if ((m & sign_mask).bit_count() & 1) else c_signs[m]
                        vec[p_indices[m]] = s
                    self.assertEqual(vec[0], 1)
                    rref_states.add(tuple(vec[1:]))
            gate_states = stabilizer_states_by_gates(n)
            self.assertEqual(len(rref_states), expected_stabilizer_count(n))
            self.assertEqual(rref_states, gate_states)

    def test_quadrat_exact_arithmetic_ordering_and_certified_bounds(self) -> None:
        s2 = QuadRat(Fraction(0), Fraction(1), 2)
        s3 = QuadRat(Fraction(0), Fraction(1), 3)
        self.assertEqual((s2 * s2), QuadRat.from_int(2, 2))
        self.assertEqual((s3 * s3), QuadRat.from_int(3, 3))
        q = QuadRat(Fraction(1075, 944), Fraction(1701, 944), 2)
        lo, hi = q.to_rational_bounds(10**12)
        self.assertLess(lo, hi)
        # Certified exact square check: (lo - a)^2 <= 2*b^2 <= (hi - a)^2
        self.assertLessEqual((lo - q.a) ** 2, 2 * q.b * q.b)
        self.assertGreaterEqual((hi - q.a) ** 2, 2 * q.b * q.b)
        self.assertAlmostEqual(q.to_float(), 3.68705219, places=6)
        self.assertEqual(QuadRat.from_json(q.to_json(), "Q_sqrt2"), q)


class TestExactMagicCertificateVerifier(unittest.TestCase):
    def test_valid_1q_2q_exact_certs_pass_zero_gap(self) -> None:
        for fn, expected_val in (
            (build_exact_cert_1q_h, HOWARD_CAMPBELL_1609_07488_TABLES["rom_H_tensor_n_exact"][1]),
            (build_exact_cert_1q_t, HOWARD_CAMPBELL_1609_07488_TABLES["rom_T_tensor_n_exact"][1]),
            (build_exact_cert_2q_cs, QuadRat(Fraction(11, 5), Fraction(0), 1)),
        ):
            res = verify_exact_magic_certificate(fn())
            self.assertTrue(res["exact_strong_duality"])
            self.assertEqual(res["lower_bound"], expected_val)
            self.assertEqual(res["upper_bound"], expected_val)
            self.assertEqual(res["gap"].sign(), 0)
            self.assertTrue(res["literature_parity_ok"])

    def test_rejects_wrong_schema(self) -> None:
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        bad["schema"] = "physproof-magic-exact-cert/v999"
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(bad)

    def test_rejects_nonzero_kernel_authority(self) -> None:
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        bad["kernel_authority"] = 1
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(bad)

    def test_rejects_nonunit_trace_target(self) -> None:
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        bad["target_pauli"][0] = [2, 1]
        with self.assertRaisesRegex(MagicFarkasGuardError, r"Tr\(rho\)"):
            verify_exact_rom_certificate(bad)

    def test_rejects_superpure_unphysical_target(self) -> None:
        # Unphysical 1-qubit Bloch vector (3, 0, 0): valid sum(w)=1, exact recon, feasible dual, gap=0!
        # Violates ONLY the quantum purity bound sum(b_k^2) <= 2^1.
        bad = {
            "schema": SCHEMA_MAGIC_EXACT_CERT,
            "kernel_authority": KERNEL_AUTHORITY,
            "cert_id": "bad_superpure",
            "state_id": "custom_unphysical",
            "n_qubits": 1,
            "field": "Q",
            "target_pauli": [[1, 1], [3, 1], [0, 1], [0, 1]],
            "primal": {
                "support": [
                    {"gens": ["+X"], "weight": [2, 1]},
                    {"gens": ["-X"], "weight": [-1, 1]},
                ]
            },
            "dual": {"y_num": [0, 1, 0, 0], "y_den": 1},
            "claimed_bounds": {"exact_strong_duality": True},
        }
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_rom_certificate(bad)

    def test_rejects_catalog_target_mismatch(self) -> None:
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        # Replace |CS> target and primal with pure stabilizer state |00> while keeping state_id="2q_cs"
        zero_target = [[1, 1] if k in (0, 3, 12, 15) else [0, 1] for k in range(16)]
        bad["target_pauli"] = zero_target
        bad["primal"]["support"] = [{"gens": ["+ZI", "+IZ"], "weight": [1, 1]}]
        bad["dual"] = {"y_num": [1] + [0] * 15, "y_den": 1}
        bad["literature_ref"] = None
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(bad, verify_catalog_target=True)

    def test_rejects_noncommuting_stabilizer_generators(self) -> None:
        with self.assertRaises(MagicFarkasGuardError):
            expand_stabilizer_generators(["+XI", "+ZI"], 2)

    def test_rejects_low_rank_dependent_stabilizer_generators(self) -> None:
        with self.assertRaises(MagicFarkasGuardError):
            expand_stabilizer_generators(["+ZI", "-ZI"], 2)

    def test_rejects_bad_primal_weight_sum(self) -> None:
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        bad["primal"]["support"][0]["weight"] = [3, 5]
        with self.assertRaisesRegex(MagicFarkasGuardError, "affine normalization"):
            verify_exact_magic_certificate(bad)

    def test_rejects_bad_primal_reconstruction_only(self) -> None:
        # Swap a stabilizer generator sign on one state while preserving sum(w) == 1
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        g0 = bad["primal"]["support"][0]["gens"][0]
        bad["primal"]["support"][0]["gens"][0] = ("-" if g0[0] == "+" else "+") + g0[1:]
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(bad)

    def test_rejects_infeasible_dual_witness(self) -> None:
        # Orthogonal dual y=(0, 0, 0, 2)/1 on |H> (target_Z == 0): lower=0 <= upper=sqrt(2),
        # so weak duality passes and ONLY exhaustive |Tr(W s)| <= 1 feasibility rejects it!
        bad = copy.deepcopy(build_exact_cert_1q_h())
        bad["dual"] = {"y_num": [0, 0, 0, 2], "y_den": 1}
        bad["claimed_bounds"] = {"exact_strong_duality": False}
        bad["literature_ref"] = None
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(bad, check_literature_ref=False)

    def test_rejects_false_strong_duality_claim_when_gap_nonzero(self) -> None:
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        # Weakening y_den makes dual strictly feasible with lower = 11/6 < 11/5 => gap > 0
        bad["dual"]["y_den"] = bad["dual"]["y_den"] + 1
        bad["claimed_bounds"] = {"exact_strong_duality": True}
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(bad, check_literature_ref=False)

    def test_rejects_gap_exceeding_max_gap(self) -> None:
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        bad["dual"]["y_den"] = bad["dual"]["y_den"] + 1
        bad["claimed_bounds"] = {"exact_strong_duality": False}
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(bad, max_gap=Fraction(1, 100), check_literature_ref=False)

    def test_rejects_literature_ref_disagreement(self) -> None:
        bad = copy.deepcopy(build_exact_cert_2q_cs())
        bad["literature_ref"] = {"source": "test", "value": 3.0, "tol": 1e-4}
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(bad, check_literature_ref=True)

    def test_valid_exact_bundle_passes(self) -> None:
        res = verify_exact_magic_bundle(_valid_exact_bundle(), require_exact_strong_duality=True)
        self.assertEqual(res["verified_count"], 3)
        self.assertEqual(res["exact_zero_gap_count"], 3)
        comp = compare_against_heinrich_gross(res["verified"])
        self.assertEqual(comp["calibration_count"], 2)
        self.assertEqual(comp["beyond_heinrich_gross_count"], 1)

    def test_bundle_rejects_duplicate_state_id(self) -> None:
        bad = _valid_exact_bundle()
        bad["certificates"].append(copy.deepcopy(bad["certificates"][0]))
        bad["certified_count"] = len(bad["certificates"])
        bad["exact_zero_gap_count"] = len(bad["certificates"])
        with self.assertRaises(MagicFarkasGuardError):
            validate_exact_magic_bundle(bad)

    def test_bundle_rejects_mismatched_certified_count(self) -> None:
        bad = _valid_exact_bundle()
        bad["certified_count"] = 99
        with self.assertRaises(MagicFarkasGuardError):
            validate_exact_magic_bundle(bad)

    def test_bundle_rejects_mismatched_zero_gap_count(self) -> None:
        bad = _valid_exact_bundle()
        bad["exact_zero_gap_count"] = 1
        with self.assertRaises(MagicFarkasGuardError):
            validate_exact_magic_bundle(bad)

    def test_bundle_rejects_nonzero_gap_when_exact_required(self) -> None:
        bad = _valid_exact_bundle()
        bad["certificates"][2]["dual"]["y_den"] += 1
        bad["certificates"][2]["claimed_bounds"] = {"exact_strong_duality": False}
        bad["exact_zero_gap_count"] = 2
        with self.assertRaises(MagicFarkasGuardError):
            validate_exact_magic_bundle(bad, require_exact_strong_duality=True, check_literature_ref=False)

    def test_bundle_rejects_pii_leak(self) -> None:
        bad = _valid_exact_bundle()
        bad["note"] = "/" + "home/" + "tester/private/file.json"
        with self.assertRaises(ValueError):
            validate_exact_magic_bundle(bad)


class TestExactCrtAndSymmetryCompression(unittest.TestCase):
    def test_wang_reconstruct_and_crt_handles_bigint_rhs_over_int64(self) -> None:
        # Regression guard: rhs entries > 2^63 must reduce mod p cleanly without C-long overflow.
        big_scale = 10**30 + 7
        mat = [[2, 1, 0], [1, 3, 1], [0, 1, 2]]
        rhs = [3 * big_scale, 5 * big_scale, 3 * big_scale]
        sol = exact_rational_solve_crt(mat, rhs, big_scale)
        self.assertEqual(sol, [Fraction(1), Fraction(1), Fraction(1)])
        self.assertEqual(wang_rational_reconstruct((3 * pow(7, -1, 1073741789)) % 1073741789, 1073741789), Fraction(3, 7))
        indep = select_independent_columns_mod_p([[(0, 1), (1, 1)], [(0, 2), (1, 2)], [(1, 1)]], 2)
        self.assertEqual(indep, [0, 2])

    def test_symmetry_auto_detector_compresses_symmetric_states(self) -> None:
        comp_5h = detect_target_pauli_symmetries(build_exact_state_target("5q_h_tensor5"), 5)
        comp_5t = detect_target_pauli_symmetries(build_exact_state_target("5q_t_tensor5"), 5)
        comp_4d = detect_target_pauli_symmetries(build_exact_state_target("4q_dicke_4_2"), 4)
        self.assertEqual(comp_5h.d_orb, 6)
        self.assertEqual(comp_5t.d_orb, 6)
        self.assertEqual(comp_4d.d_orb, 7)

    def test_catalog_targets_all_pass_exact_purity_and_trace_checks(self) -> None:
        for sid, entry in MAGIC_STATE_CATALOG.items():
            vec = build_exact_state_target(sid)
            d_rad = {"Q": 1, "Q_sqrt2": 2, "Q_sqrt3": 3}[entry.field]
            self.assertEqual(len(vec), 1 << (2 * entry.n_qubits), sid)
            self.assertEqual(vec[0], QuadRat.from_int(1, d_rad), sid)
            purity = QuadRat.from_int(0, d_rad)
            for v in vec:
                purity = purity + v * v
            self.assertEqual(purity, QuadRat.from_int(1 << entry.n_qubits, d_rad), sid)


class TestCommittedMagic3q5qBundle(unittest.TestCase):
    def test_committed_24_state_exact_bundle_passes_exhaustive_verification(self) -> None:
        bundle_path = (
            Path(__file__).resolve().parent.parent
            / "docs"
            / "research"
            / "2026-12-31_gpu7_magic_3q_5q_exact_certificates.json"
        )
        if not bundle_path.is_file():
            self.skipTest("Committed 3q-5q exact certificate bundle is not staged in mutation sandbox")
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        res = verify_exact_magic_bundle(
            bundle,
            verify_catalog_targets=True,
            max_gap=Fraction(0),
            require_exact_strong_duality=True,
            check_literature_ref=True,
        )
        self.assertEqual(res["verified_count"], 24)
        self.assertEqual(res["exact_zero_gap_count"], 24)
        self.assertEqual(res["by_qubit_count"], {3: 6, 4: 10, 5: 8})

        comp = compare_against_heinrich_gross(res["verified"])
        self.assertEqual(comp["calibration_count"], 6)
        self.assertEqual(comp["beyond_heinrich_gross_count"], 18)

        by_id = {r["state_id"]: r["lower_bound"] for r in res["verified"]}
        expected_exact = {
            "3q_ccz": QuadRat(Fraction(23, 9), Fraction(0), 1),
            "3q_hoggar": QuadRat(Fraction(19, 5), Fraction(0), 1),
            "3q_h_tensor3": QuadRat(Fraction(1, 3), Fraction(4, 3), 2),
            "3q_t_tensor3": QuadRat(Fraction(1, 2), Fraction(3, 2), 3),
            "3q_w3": QuadRat(Fraction(5, 3), Fraction(0), 1),
            "3q_cs_tri": QuadRat(Fraction(11, 5), Fraction(0), 1),
            "4q_h_tensor4": QuadRat(Fraction(3, 5), Fraction(8, 5), 2),
            "4q_t_tensor4": QuadRat(Fraction(13, 11), Fraction(20, 11), 3),
            "4q_choi_u2": QuadRat(Fraction(23, 5), Fraction(0), 1),
            "4q_cccz": QuadRat(Fraction(7, 2), Fraction(0), 1),
            "4q_cs_tensor2": QuadRat(Fraction(79, 19), Fraction(0), 1),
            "4q_w4": QuadRat(Fraction(23, 9), Fraction(0), 1),
            "4q_dicke_4_2": QuadRat(Fraction(5, 3), Fraction(0), 1),
            "4q_cs_ring4": QuadRat(Fraction(23, 9), Fraction(0), 1),
            "4q_ccz123_cs34": QuadRat(Fraction(4, 1), Fraction(0), 1),
            "4q_h_otimes_ccz": QuadRat(Fraction(55, 63), Fraction(106, 63), 2),
            "5q_h_tensor5": QuadRat(Fraction(1075, 944), Fraction(1701, 944), 2),
            "5q_t_tensor5": QuadRat(Fraction(105, 38), Fraction(36, 19), 3),
            "5q_ccccz": QuadRat(Fraction(43, 12), Fraction(0), 1),
            "5q_cs_otimes_ccz": QuadRat(Fraction(320, 63), Fraction(0), 1),
            "5q_w5": QuadRat(Fraction(31, 9), Fraction(0), 1),
            "5q_dicke_5_2": QuadRat(Fraction(3, 1), Fraction(0), 1),
            "5q_ccz123_ccz345": QuadRat(Fraction(53, 13), Fraction(0), 1),
            "5q_cs_ring5": QuadRat(Fraction(117, 32), Fraction(0), 1),
        }
        self.assertEqual(by_id, expected_exact)

        # Exact strict submultiplicativity witnesses certified over all 36,720 / 2,423,520 states
        self.assertLess(by_id["4q_cs_tensor2"], QuadRat(Fraction(121, 25), Fraction(0), 1))
        self.assertLess(by_id["5q_cs_otimes_ccz"], QuadRat(Fraction(253, 45), Fraction(0), 1))
        self.assertLess(by_id["4q_h_otimes_ccz"], QuadRat(Fraction(0), Fraction(23, 9), 2))


if __name__ == "__main__":
    unittest.main()
