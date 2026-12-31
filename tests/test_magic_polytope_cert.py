"""Unit and end-to-end tests for quantum magic-state Farkas guard and pure-CIC_0 certificates."""
from __future__ import annotations

import copy
from fractions import Fraction
from functools import partial
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from campaigns.magic_polytope_cert import (
    HEINRICH_GROSS_1807_10296_TABLES,
    HOWARD_CAMPBELL_1609_07488_TABLES,
    MAGIC_STATE_CATALOG,
    build_exact_cert_1q_h,
    build_exact_cert_1q_t,
    build_exact_cert_2q_cs,
    build_exact_state_target,
    compare_against_heinrich_gross,
    default_magic_certificate_specs,
    enumerate_stabilizer_vertices,
    generate_magic_polytope_receipt,
    locate_noetheron_wasm,
    pauli_expectations_ccz_3q,
    pauli_expectations_cs_2q,
    primal_rom_decomposition_cs_2q,
    qutrit_hudson_strange_witness,
    verify_exact_magic_certificate,
)
from campaigns.magic_polytope_gpu_worker import (
    PILOT_STATE_IDS,
    MagicWorkerError,
    build_standalone_target,
    exact_rational_solve_crt,
    gpu7_pilot_registration_dict,
    verify_fp64_gpu_hardware_lock,
    wang_rational_reconstruct,
)
from forge.nanoda_fastpath import locate_kernel, resolve_default_kernel_wasm
from guards.magic_farkas_guard import (
    GPU7_PILOT_MAX_CU,
    KERNEL_AUTHORITY,
    SCHEMA_MAGIC_EXACT_CERT,
    SCHEMA_MAGIC_FARKAS_RECEIPT,
    SCHEMA_MAGIC_GPU7_PILOT_RESULT,
    MagicFarkasGuardError,
    QuadRat,
    exact_dual_max_over_stabilizers,
    expand_stabilizer_generators,
    expected_lagrangian_count,
    expected_stabilizer_count,
    iter_lagrangian_subspaces,
    validate_farkas_witness_spec,
    validate_gpu7_pilot_result,
    validate_magic_cert_receipt,
    validate_primal_rom_decomposition,
    verify_exact_rom_certificate,
)


def _valid_spec_kwargs() -> dict:
    return {
        "vertices": (
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ),
        "target_num": (577, 577, 577),
        "target_den": 1000,
        "dual_y": (1, 1, 1),
        "bound_b": 1,
        "bound_abs": 1,
    }


def _valid_receipt() -> dict:
    return {
        "schema": SCHEMA_MAGIC_FARKAS_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "compute_pool": "U3",
        "certificates": [
            {
                "id": "magic_1q_t",
                "decl": "MagicFarkas.cert_magic_1q_t",
                "tier": "zero_axiom",
                "axioms": [],
                "quots_used": [],
                "opaques_used": [],
                "kernel_wasm_ok": True,
                "kernel_proves_target": True,
                "kernel_changed_builtins": [],
                "kernel_wasm_ms": 62.5,
                "noetheron_wasm_ok": True,
                "noetheron_flags": 0,
                "noetheron_wasm_ms": 1.8,
            }
        ],
        "tamper_mutants": [
            {"id": "mutant_stabilizer_target", "rejected": True},
            {"id": "mutant_weakened_bound", "rejected": True},
            {"id": "mutant_corrupted_bdag_crc", "rejected": True},
            {"id": "mutant_smuggled_axiom", "rejected": True},
        ],
    }


class TestMagicFarkasGuard(unittest.TestCase):
    def test_valid_farkas_spec_passes(self) -> None:
        out = validate_farkas_witness_spec(**_valid_spec_kwargs())
        self.assertEqual(out["dim"], 3)
        self.assertEqual(out["num_vertices"], 6)
        self.assertEqual(out["max_vertex_dot"], 1)
        self.assertEqual(out["target_dot_num"], 1731)
        self.assertEqual(out["margin_num"], 731)
        self.assertAlmostEqual(out["rom_lower_bound"], 1.731, places=6)

    def test_rejects_float_or_bool_entries(self) -> None:
        bad = _valid_spec_kwargs()
        bad["target_num"] = (577.0, 577, 577)
        with self.assertRaises(MagicFarkasGuardError):
            validate_farkas_witness_spec(**bad)
        bad2 = _valid_spec_kwargs()
        bad2["bound_b"] = True
        with self.assertRaises(MagicFarkasGuardError):
            validate_farkas_witness_spec(**bad2)

    def test_rejects_nonpositive_denominator(self) -> None:
        bad = _valid_spec_kwargs()
        bad["target_den"] = 0
        with self.assertRaises(MagicFarkasGuardError):
            validate_farkas_witness_spec(**bad)

    def test_rejects_vertex_violating_bound(self) -> None:
        bad = _valid_spec_kwargs()
        bad["bound_b"] = 0
        with self.assertRaises(MagicFarkasGuardError):
            validate_farkas_witness_spec(**bad)

    def test_rejects_violated_symmetric_rom_bound(self) -> None:
        bad = _valid_spec_kwargs()
        bad["dual_y"] = (2, 1, 1)
        bad["bound_b"] = 2
        bad["bound_abs"] = 1
        with self.assertRaises(MagicFarkasGuardError):
            validate_farkas_witness_spec(**bad)

    def test_rejects_classical_stabilizer_target_not_separated(self) -> None:
        bad = _valid_spec_kwargs()
        bad["target_num"] = (0, 0, 1000)
        with self.assertRaises(MagicFarkasGuardError):
            validate_farkas_witness_spec(**bad)

    def test_valid_receipt_passes(self) -> None:
        validate_magic_cert_receipt(_valid_receipt())

    def test_rejects_nonzero_kernel_authority(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["kernel_authority"] = 1
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec)

    def test_rejects_non_zero_axiom_or_smuggled_axiom(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["axioms"] = ["propext"]
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec)
        rec2 = copy.deepcopy(_valid_receipt())
        rec2["certificates"][0]["tier"] = "standard"
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec2)

    def test_rejects_nonzero_noetheron_flags(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["noetheron_flags"] = 1
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec)

    def test_rejects_false_proves_target_or_changed_builtins(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["kernel_proves_target"] = False
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec)

    def test_rejects_changed_builtins_only(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["kernel_changed_builtins"] = ["Nat.add"]
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec)

    def test_rejects_wasm_latency_over_200ms(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["kernel_wasm_ms"] = 205.0
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec)
        rec2 = copy.deepcopy(_valid_receipt())
        rec2["certificates"][0]["noetheron_wasm_ms"] = 250.0
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec2)

    def test_rejects_survived_or_insufficient_tamper_mutants(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["tamper_mutants"][0]["rejected"] = False
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec)
        rec2 = copy.deepcopy(_valid_receipt())
        rec2["tamper_mutants"] = rec2["tamper_mutants"][:2]
        with self.assertRaises(MagicFarkasGuardError):
            validate_magic_cert_receipt(rec2)

    def test_primal_rom_cs_2q_exact_11_fifths_passes(self) -> None:
        verts = enumerate_stabilizer_vertices(2)
        spec = next(s for s in default_magic_certificate_specs() if s.cert_id == "magic_2q_cs")
        w_num, w_den = primal_rom_decomposition_cs_2q()
        out = validate_primal_rom_decomposition(
            vertices=verts,
            target_num=spec.target_num,
            target_den=spec.target_den,
            weights_num=w_num,
            weights_den=w_den,
            dual_y=spec.full_dual_y,
            dual_y0=spec.full_dual_y0,
            dual_bound_abs=spec.full_bound_abs,
        )
        self.assertEqual(out["support_size"], 10)
        self.assertEqual(out["l1_num"], 22)
        self.assertEqual(out["weights_den"], 10)
        self.assertAlmostEqual(out["rom_exact"], 2.2, places=9)

    def test_primal_rom_rejects_bad_sum_only(self) -> None:
        # w=(1,-1)/2 has exact recon (1-(-1))/2=1 and L1=1=dual, violating ONLY sum(w)=0 != 2.
        with self.assertRaises(MagicFarkasGuardError):
            validate_primal_rom_decomposition(
                vertices=((1,), (-1,)),
                target_num=(1,),
                target_den=1,
                weights_num=(1, -1),
                weights_den=2,
                dual_y=(1,),
                dual_y0=0,
                dual_bound_abs=1,
            )

    def test_primal_rom_rejects_bad_recon_only(self) -> None:
        # w=(1,0)/1 has sum=1 and L1=1=dual, violating ONLY coordinate reconstruction (1,0) != (0,1).
        with self.assertRaises(MagicFarkasGuardError):
            validate_primal_rom_decomposition(
                vertices=((1, 0), (0, 1)),
                target_num=(0, 1),
                target_den=1,
                weights_num=(1, 0),
                weights_den=1,
                dual_y=(1, 1),
                dual_y0=0,
                dual_bound_abs=1,
            )

    def test_primal_rom_rejects_duality_gap_only(self) -> None:
        verts = enumerate_stabilizer_vertices(2)
        spec = next(s for s in default_magic_certificate_specs() if s.cert_id == "magic_2q_cs")
        w_num, w_den = primal_rom_decomposition_cs_2q()
        with self.assertRaises(MagicFarkasGuardError):
            validate_primal_rom_decomposition(
                vertices=verts,
                target_num=spec.target_num,
                target_den=spec.target_den,
                weights_num=w_num,
                weights_den=w_den,
                dual_y=spec.full_dual_y,
                dual_y0=spec.full_dual_y0,
                dual_bound_abs=spec.full_bound_abs + 1,
            )

    def test_qutrit_hudson_strange_witness_passes(self) -> None:
        w = qutrit_hudson_strange_witness()
        self.assertEqual(w["stabilizer_states"], 12)
        self.assertTrue(w["all_stabilizer_wigner_nonneg"])
        self.assertEqual(w["strange_rom_exact"], "3")
        self.assertEqual(w["strong_duality"]["l1_num"], 12)
        self.assertEqual(w["strong_duality"]["weights_den"], 4)
        self.assertEqual(len(w["lines"]), 12)
        for line in w["lines"]:
            self.assertEqual(len(line["coords"]), 3)
            self.assertEqual(len({tuple(pt) for pt in line["coords"]}), 3)


class TestMagicPolytopeCampaign(unittest.TestCase):
    def test_stabilizer_vertex_enumeration_exact_counts(self) -> None:
        v1 = enumerate_stabilizer_vertices(1)
        v2 = enumerate_stabilizer_vertices(2)
        v3 = enumerate_stabilizer_vertices(3)
        self.assertEqual(len(v1), 6)
        self.assertEqual(len(v2), 60)
        self.assertEqual(len(v3), 1080)
        self.assertTrue(all(len(v) == 3 for v in v1))
        self.assertTrue(all(len(v) == 15 for v in v2))
        self.assertTrue(all(len(v) == 63 for v in v3))

    def test_all_default_specs_validate_against_full_polytopes(self) -> None:
        for spec in default_magic_certificate_specs():
            verts = enumerate_stabilizer_vertices(spec.n_qubits)
            res = validate_farkas_witness_spec(
                vertices=verts,
                target_num=spec.target_num,
                target_den=spec.target_den,
                dual_y=spec.full_dual_y,
                bound_b=spec.full_bound_b,
            )
            self.assertGreater(res["margin_num"], 0, spec.cert_id)

    def test_end_to_end_dual_wasm_and_tamper_mutants(self) -> None:
        if shutil.which("node") is None or resolve_default_kernel_wasm() is None:
            self.skipTest("Node.js or a local kernel.wasm is not available")
        try:
            nwasm = locate_noetheron_wasm(None)
        except FileNotFoundError:
            self.skipTest("Local noetheron.wasm is not available")
        _, kwasm = locate_kernel(None)  # a kernel that is there but fails its self-test is an error, not a skip
        with tempfile.TemporaryDirectory(prefix="pp-magic-e2e-") as td:
            specs = default_magic_certificate_specs()[:3]  # 1q_T, 1q_H, 2q_CS (< 1s total)
            # Is the certificate right? The time budget would answer how busy this machine is, so it is lifted here;
            # test_rejects_... above checks that the guard enforces it.
            validate = partial(validate_magic_cert_receipt, max_wasm_ms=float("inf"))
            with mock.patch("campaigns.magic_polytope_cert.validate_magic_cert_receipt", validate):
                receipt = generate_magic_polytope_receipt(
                    Path(td),
                    kernel_wasm_path=kwasm,
                    noetheron_wasm_path=nwasm,
                    specs=specs,
                )
            validate(receipt)
            self.assertEqual(len(receipt["certificates"]), 4)
            cert_ids = {c["id"] for c in receipt["certificates"]}
            self.assertIn("magic_2q_cs_exact_rom", cert_ids)
            for cert in receipt["certificates"]:
                self.assertTrue(cert["kernel_proves_target"], cert["id"])
                self.assertEqual(cert["kernel_changed_builtins"], [], cert["id"])
            sd_cert = next(c for c in receipt["certificates"] if c["id"] == "magic_2q_cs_exact_rom")
            self.assertEqual(sd_cert["primal_support_vertices"], 10)
            self.assertEqual(sd_cert["axioms"], [])
            self.assertEqual(sd_cert["noetheron_flags"], 0)
            self.assertEqual(len(receipt["tamper_mutants"]), 5)
            self.assertTrue(all(m["rejected"] for m in receipt["tamper_mutants"]))
            self.assertEqual(receipt["primal_dual_cs_2q"]["support_vertices"], 10)
            pm_meas = receipt["peres_mermin_e3_benchmarks"]["measurements"]
            self.assertEqual(len(pm_meas), 2)
            self.assertEqual(len(receipt["qutrit_hudson_witness"]["lines"]), 12)
            self.assertEqual(receipt["qutrit_hudson_witness"]["strange_rom_value"], 3)


def _synthetic_gpu7_pilot_payload() -> dict:
    cert_cs = build_exact_cert_2q_cs()
    certs = []
    for sid in ("1q_h", "1q_t", "2q_cs"):
        c = build_exact_cert_1q_h() if sid == "1q_h" else build_exact_cert_1q_t() if sid == "1q_t" else copy.deepcopy(cert_cs)
        certs.append(c)
    return {
        "schema": SCHEMA_MAGIC_GPU7_PILOT_RESULT,
        "kernel_authority": KERNEL_AUTHORITY,
        "lane": "gpu-7",
        "machine_type": "h100",
        "precision": "fp64",
        "allow_tf32": False,
        "spend_cu": 2.4,
        "pilot_certified_states_passed": 3,
        "certificates": certs,
    }


class TestExactMagicCertificates(unittest.TestCase):
    def test_quadrat_exact_arithmetic_and_enclosure(self) -> None:
        s2 = QuadRat(Fraction(0), Fraction(1), 2)
        one = QuadRat.from_int(1, 2)
        self.assertEqual((s2 * s2), QuadRat.from_int(2, 2))
        self.assertGreater(s2, one)
        self.assertEqual((one / s2), QuadRat(Fraction(0), Fraction(1, 2), 2))
        lo, hi = s2.to_rational_bounds(10**12)
        self.assertLessEqual(lo * lo, Fraction(2))
        self.assertGreater(hi * hi, Fraction(2))
        with self.assertRaises(MagicFarkasGuardError):
            QuadRat(Fraction(1), Fraction(1), 1)
        with self.assertRaises(MagicFarkasGuardError):
            QuadRat.from_json([1.5, 2], "Q")

    def test_canonical_lagrangian_enumerator_matches_n1_n2_n3_and_counts_n4(self) -> None:
        for n in (1, 2, 3):
            verts = set()
            sub_cnt = 0
            dim = 4**n
            for p_idx, c_sgn in iter_lagrangian_subspaces(n):
                sub_cnt += 1
                for sm in range(1 << n):
                    vec = [0] * (dim - 1)
                    for m in range(1, 1 << n):
                        s = -c_sgn[m] if ((m & sm).bit_count() & 1) else c_sgn[m]
                        vec[p_idx[m] - 1] = s
                    verts.add(tuple(vec))
            self.assertEqual(sub_cnt, expected_lagrangian_count(n))
            self.assertEqual(len(verts), expected_stabilizer_count(n))
            self.assertEqual(verts, set(enumerate_stabilizer_vertices(n)))
        res4 = exact_dual_max_over_stabilizers([1] + [0] * 255, 4)
        self.assertEqual(res4["subspaces_checked"], 2295)
        self.assertEqual(res4["states_checked"], 36720)
        self.assertEqual(res4["max_abs_dot"], 1)

    def test_catalog_states_exact_purity_and_worker_parity(self) -> None:
        cs_num, cs_den = pauli_expectations_cs_2q()
        cs_vec = build_exact_state_target("2q_cs")
        self.assertEqual([x.a for x in cs_vec[1:]], [Fraction(v, cs_den) for v in cs_num])
        ccz_num, ccz_den = pauli_expectations_ccz_3q()
        ccz_vec = build_exact_state_target("3q_ccz")
        self.assertEqual([x.a for x in ccz_vec[1:]], [Fraction(v, ccz_den) for v in ccz_num])
        self.assertEqual(HEINRICH_GROSS_1807_10296_TABLES["stab_counts"][5], 2423520)
        self.assertEqual(HOWARD_CAMPBELL_1609_07488_TABLES["rom_multi_qubit_numerical"]["3q_hoggar"], 3.8)

        for sid, entry in MAGIC_STATE_CATALOG.items():
            vec = build_exact_state_target(sid)
            d = vec[0].d
            self.assertEqual(len(vec), 4**entry.n_qubits, sid)
            self.assertEqual(vec[0], QuadRat.from_int(1, d), sid)
            purity = QuadRat.from_int(0, d)
            for x in vec:
                purity = purity + (x * x)
            self.assertEqual(purity, QuadRat.from_int(1 << entry.n_qubits, d), sid)
            wn, wf, wvec = build_standalone_target(sid)
            self.assertEqual(wn, entry.n_qubits, sid)
            self.assertEqual(wf, entry.field, sid)
            self.assertEqual([x.to_json() for x in wvec], [x.to_json() for x in vec], sid)

    def test_baseline_exact_strong_duality_certificates_pass(self) -> None:
        summaries = []
        for builder in (build_exact_cert_1q_h, build_exact_cert_1q_t, build_exact_cert_2q_cs):
            res = verify_exact_magic_certificate(builder())
            self.assertTrue(res["exact_strong_duality"], res["state_id"])
            self.assertEqual(res["gap"].sign(), 0)
            summaries.append(res)
        self.assertEqual(summaries[0]["lower_bound"], QuadRat(Fraction(0), Fraction(1), 2))
        self.assertEqual(summaries[1]["lower_bound"], QuadRat(Fraction(0), Fraction(1), 3))
        self.assertEqual(summaries[2]["lower_bound"], QuadRat(Fraction(11, 5), Fraction(0), 1))
        comp = compare_against_heinrich_gross(summaries)
        self.assertEqual(comp["calibration_count"], 2)
        self.assertEqual(comp["beyond_heinrich_gross_count"], 1)

    def test_expand_stabilizer_generators_valid_passes(self) -> None:
        exp = expand_stabilizer_generators(["+XZ", "+YY"], 2)
        self.assertEqual(len(exp), 4)
        self.assertEqual(dict(exp)[0], 1)

    def test_expand_stabilizer_generators_rejects_noncommuting_only(self) -> None:
        with self.assertRaises(MagicFarkasGuardError):
            expand_stabilizer_generators(["+XI", "+ZI"], 2)

    def test_expand_stabilizer_generators_rejects_dependent_rank_only(self) -> None:
        with self.assertRaises(MagicFarkasGuardError):
            expand_stabilizer_generators(["+ZI", "+ZI"], 2)

    def test_exact_cert_rejects_purity_bound_violation_only(self) -> None:
        cert = {
            "schema": SCHEMA_MAGIC_EXACT_CERT,
            "kernel_authority": KERNEL_AUTHORITY,
            "cert_id": "bad_purity",
            "state_id": "synthetic_unphysical",
            "n_qubits": 1,
            "field": "Q",
            "target_pauli": [[1, 1], [2, 1], [0, 1], [0, 1]],
            "primal": {
                "support": [
                    {"gens": ["+X"], "weight": [3, 2]},
                    {"gens": ["-X"], "weight": [-1, 2]},
                ]
            },
            "dual": {"y_num": [0, 1, 0, 0], "y_den": 1},
            "claimed_bounds": {"exact_strong_duality": True},
        }
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_rom_certificate(cert, check_literature_ref=False)

    def test_exact_cert_rejects_spoofed_catalog_target_only(self) -> None:
        cert = {
            "schema": SCHEMA_MAGIC_EXACT_CERT,
            "kernel_authority": KERNEL_AUTHORITY,
            "cert_id": "spoofed_cs",
            "state_id": "2q_cs",
            "n_qubits": 2,
            "field": "Q",
            "target_pauli": [x.to_json() for x in build_exact_state_target("2q_cs")],
            "primal": {"support": [{"gens": ["+ZI", "+IZ"], "weight": [1, 1]}]},
            "dual": {"y_num": [1] + [0] * 15, "y_den": 1},
            "claimed_bounds": {"exact_strong_duality": True},
        }
        # Set target_pauli to |00> so everything EXCEPT catalog target parity is valid
        zero_target = [[0, 1]] * 16
        for idx, sgn in expand_stabilizer_generators(["+ZI", "+IZ"], 2):
            zero_target[idx] = [sgn, 1]
        cert["target_pauli"] = zero_target
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(cert, verify_catalog_target=True, check_literature_ref=False)

    def test_exact_cert_rejects_primal_reconstruction_mismatch_only(self) -> None:
        cert = {
            "schema": SCHEMA_MAGIC_EXACT_CERT,
            "kernel_authority": KERNEL_AUTHORITY,
            "cert_id": "bad_recon",
            "state_id": "synthetic_x",
            "n_qubits": 1,
            "field": "Q",
            "target_pauli": [[1, 1], [1, 1], [0, 1], [0, 1]],
            "primal": {"support": [{"gens": ["+Z"], "weight": [1, 1]}]},
            "dual": {"y_num": [1, 0, 0, 0], "y_den": 1},
            "claimed_bounds": {"exact_strong_duality": True},
        }
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_rom_certificate(cert, check_literature_ref=False)

    def test_exact_cert_rejects_infeasible_dual_only(self) -> None:
        cert = {
            "schema": SCHEMA_MAGIC_EXACT_CERT,
            "kernel_authority": KERNEL_AUTHORITY,
            "cert_id": "bad_dual",
            "state_id": "synthetic_mixed",
            "n_qubits": 1,
            "field": "Q",
            "target_pauli": [[1, 1], [0, 1], [0, 1], [0, 1]],
            "primal": {
                "support": [
                    {"gens": ["+X"], "weight": [1, 2]},
                    {"gens": ["-X"], "weight": [1, 2]},
                ]
            },
            "dual": {"y_num": [1, 2, 0, 0], "y_den": 1},
            "claimed_bounds": {"exact_strong_duality": True},
        }
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_rom_certificate(cert, check_literature_ref=False)

    def test_exact_cert_rejects_false_strong_duality_claim_only(self) -> None:
        cert = build_exact_cert_2q_cs()
        cert["dual"] = {"y_num": [1] + [0] * 15, "y_den": 1}
        cert["claimed_bounds"] = {"exact_strong_duality": True}
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(cert, check_literature_ref=False)

    def test_exact_cert_rejects_literature_parity_mismatch_only(self) -> None:
        cert = build_exact_cert_2q_cs()
        cert["literature_ref"] = {"source": "synthetic", "value": 3.5, "tol": 1e-4}
        with self.assertRaises(MagicFarkasGuardError):
            verify_exact_magic_certificate(cert, check_literature_ref=True)

    def test_gpu7_pilot_result_validator_positive_and_negatives(self) -> None:
        payload = _synthetic_gpu7_pilot_payload()
        out = validate_gpu7_pilot_result(
            payload,
            verify_certificates=True,
            expected_targets={s: build_exact_state_target(s) for s in ("1q_h", "1q_t", "2q_cs")},
            required_states=("1q_h", "1q_t", "2q_cs"),
        )
        self.assertEqual(out["verdict"], "GO")
        self.assertEqual(out["verified_count"], 3)
        self.assertEqual(out["exact_zero_gap_count"], 3)

    def test_gpu7_pilot_result_rejects_non_fp64_sku_only(self) -> None:
        payload = _synthetic_gpu7_pilot_payload()
        payload["machine_type"] = "l4"
        with self.assertRaises(MagicFarkasGuardError):
            validate_gpu7_pilot_result(
                payload,
                verify_certificates=False,
                required_states=("1q_h", "1q_t", "2q_cs"),
            )

    def test_gpu7_pilot_result_rejects_spend_over_cap_only(self) -> None:
        payload = _synthetic_gpu7_pilot_payload()
        payload["spend_cu"] = GPU7_PILOT_MAX_CU + 0.5
        with self.assertRaises(MagicFarkasGuardError):
            validate_gpu7_pilot_result(
                payload,
                verify_certificates=False,
                required_states=("1q_h", "1q_t", "2q_cs"),
            )


class TestMagicPolytopeGpu7Worker(unittest.TestCase):
    def test_pilot_registration_contract_matches_prereg(self) -> None:
        reg = gpu7_pilot_registration_dict()
        self.assertEqual(reg["lane"], "gpu-7")
        self.assertEqual(reg["metric_name"], "pilot_certified_states_passed")
        self.assertEqual(reg["comparison_op"], ">=")
        self.assertEqual(reg["threshold"], 7.0)
        self.assertEqual(reg["max_pilot_cu"], 9.0)
        self.assertEqual(len(PILOT_STATE_IDS), 7)

    def test_fp64_hardware_lock_accepts_h100_a100_and_rejects_fp32(self) -> None:
        self.assertEqual(
            verify_fp64_gpu_hardware_lock(
                device_name="NVIDIA H100 80GB HBM3",
                dtype_name="torch.float64",
                allow_tf32=False,
            ),
            "h100",
        )
        self.assertEqual(
            verify_fp64_gpu_hardware_lock(
                device_name="NVIDIA A100-SXM4-40GB",
                dtype_name="float64",
                allow_tf32=False,
            ),
            "a100",
        )
        with self.assertRaises(MagicWorkerError):
            verify_fp64_gpu_hardware_lock(
                device_name="NVIDIA L4",
                dtype_name="float64",
                allow_tf32=False,
            )

    def test_fp64_hardware_lock_rejects_float32_only(self) -> None:
        with self.assertRaises(MagicWorkerError):
            verify_fp64_gpu_hardware_lock(
                device_name="NVIDIA H100 80GB HBM3",
                dtype_name="float32",
                allow_tf32=False,
            )

    def test_exact_rational_solve_crt_reconstructs_cs_2q_primal(self) -> None:
        # Exact rational reconstruction check + full 2q_cs 16x10 overdetermined solve
        m = 1073741789 * 1073741783
        self.assertEqual(wang_rational_reconstruct((11 * pow(5, -1, m)) % m, m), Fraction(11, 5))
        cert = build_exact_cert_2q_cs()
        support = cert["primal"]["support"]
        mat_rows = [[0] * len(support) for _ in range(16)]
        for j, entry in enumerate(support):
            for p_idx, sgn in expand_stabilizer_generators(entry["gens"], 2):
                mat_rows[p_idx][j] = sgn
        cs_target = build_exact_state_target("2q_cs")
        rhs_num = [int(x.a * 2) for x in cs_target]
        sol = exact_rational_solve_crt(mat_rows, rhs_num, 2)
        self.assertIsNotNone(sol)
        expected_w = [Fraction(entry["weight"][0], entry["weight"][1]) for entry in support]
        self.assertEqual(sol, expected_w)

    def test_exact_rational_solve_crt_rejects_inconsistent_overdetermined_system(self) -> None:
        # x = 1 and x = 2 has no exact solution; CRT must fail closed via exact row verification!
        sol = exact_rational_solve_crt([[1], [1]], [1, 2], 1)
        self.assertIsNone(sol)


if __name__ == "__main__":
    unittest.main()
