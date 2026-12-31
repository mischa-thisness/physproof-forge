"""Unit and end-to-end tests for quantum magic-state Farkas guard and pure-CIC_0 certificates."""
from __future__ import annotations

import copy
from functools import partial
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from campaigns.magic_polytope_cert import (
    CCZ_SYMM_THEORY_FILES,
    _deaccelerate_nat_ops_ndjson,
    _elaborate_magic_cic0,
    ccz_3q_orbits_and_sparse_primal,
    default_magic_certificate_specs,
    enumerate_stabilizer_vertices,
    exact_quad_1q_specs,
    generate_magic_polytope_receipt,
    locate_noetheron_wasm,
    pauli_index_to_label,
    primal_rom_decomposition_cs_2q,
    qutrit_hudson_strange_witness,
    qutrit_strange_strong_duality_data,
    render_ccz_lower_cic0_source,
    render_ccz_lower_orbits_cic0_source,
)
from forge.cic0.elab import CicError, Elaborator
from forge.cic0.export import export_closure
from forge.nanoda_fastpath import locate_kernel, resolve_default_kernel_wasm
from guards.magic_farkas_guard import (
    CCZ_LOWER_EXACT_CONCLUSION_CONE_SHA256,
    KERNEL_AUTHORITY,
    SCHEMA_MAGIC_FARKAS_RECEIPT,
    MagicFarkasGuardError,
    validate_farkas_witness_spec,
    validate_magic_cert_receipt,
    validate_named_magic_state,
    validate_primal_rom_decomposition,
    validate_split_implication_closures,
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


def _tiny_split_closures() -> tuple[str, str, str, str]:
    """Tiny pure-CIC_0 closures (`P`, `P -> Q`, mismatched `P'`, and dependent arrow) for fast guard tests."""
    src = """
inductive Bit : Type | z : Bit | o : Bit
inductive PA : Prop | mk : PA
inductive PB : Prop | mk : PB
inductive Dep (b : Bit) : Prop | mk : Dep b
theorem lem_ok : PA := PA.mk
theorem lem_other : PB := PB.mk
theorem main_ok : PA → PB := fun _ => PB.mk
theorem main_dep : ∀ (b : Bit), Dep b := fun b => Dep.mk
"""
    el = Elaborator()
    el.load(src)
    return (
        export_closure(el.env, ["lem_ok"]),
        export_closure(el.env, ["main_ok"]),
        export_closure(el.env, ["lem_other"]),
        export_closure(el.env, ["main_dep"]),
    )


def _valid_split_receipt() -> dict:
    rec = _valid_receipt()
    orb_sha = "a" * 64
    rec["certificates"].extend([
        {
            "id": "magic_3q_ccz_rom_lower_orbits",
            "decl": "MagicFarkas.cert_magic_3q_ccz_rom_lower_orbits",
            "tier": "zero_axiom",
            "axioms": [],
            "quots_used": [],
            "opaques_used": [],
            "kernel_wasm_ok": True,
            "kernel_proves_target": True,
            "kernel_changed_builtins": [],
            "kernel_wasm_ms": 57.3,
            "kernel_statement_and_type_cone_sha256": orb_sha,
            "noetheron_wasm_ok": True,
            "noetheron_flags": 0,
            "noetheron_wasm_ms": 2.1,
        },
        {
            "id": "magic_3q_ccz_rom_lower",
            "decl": "MagicFarkas.cert_magic_3q_ccz_rom_lower",
            "tier": "zero_axiom",
            "axioms": [],
            "quots_used": [],
            "opaques_used": [],
            "kernel_wasm_ok": True,
            "kernel_proves_target": True,
            "kernel_changed_builtins": [],
            "kernel_wasm_ms": 59.6,
            "kernel_statement_and_type_cone_sha256": "b" * 64,
            "noetheron_wasm_ok": True,
            "noetheron_flags": 0,
            "noetheron_wasm_ms": 2.9,
        },
    ])
    rec["primal_dual_ccz_3q"] = {
        "lower_orbits_cert_id": "magic_3q_ccz_rom_lower_orbits",
        "lower_bound_cert_id": "magic_3q_ccz_rom_lower",
        "attained_cert_id": "magic_3q_ccz_rom_attained",
        "split_linkage": {
            "lemma_decl": "MagicFarkas.cert_magic_3q_ccz_rom_lower_orbits",
            "main_decl": "MagicFarkas.cert_magic_3q_ccz_rom_lower",
            "modus_ponens_valid": True,
            "premise_cone_sha256": orb_sha,
            "conclusion_cone_sha256": CCZ_LOWER_EXACT_CONCLUSION_CONE_SHA256,
        },
    }
    return rec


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

    def _named_states(self) -> dict[str, dict]:
        specs = {q["state"]: q["spec"] for q in exact_quad_1q_specs()}
        specs["|CCZ>"] = ccz_3q_orbits_and_sparse_primal()
        specs["|Strange>"] = qutrit_strange_strong_duality_data()["spec"]
        return {
            name: {k: spec[k] for k in ("vertices", "target_num", "target_den", "d") if k in spec}
            for name, spec in specs.items()
        }

    def test_named_magic_states_pass(self) -> None:
        # The guard counts the states from gates and the targets from amplitudes, the campaign from Pauli groups.
        states = self._named_states()
        for name, spec in states.items():
            validate_named_magic_state(name, **spec)
        self.assertEqual({name: len(spec["vertices"]) for name, spec in states.items()},
                         {"|H>": 6, "|T>": 6, "|CCZ>": 1080, "|Strange>": 12})

    def test_named_magic_state_rejects_wrong_vertices_only(self) -> None:
        for name, spec in self._named_states().items():
            verts = tuple(spec["vertices"])
            flipped = (*verts[0][:-1], 1 - verts[0][-1])
            for what, bad in (("missing", verts[1:]), ("twice", (*verts, verts[0])), ("no state", (flipped, *verts[1:]))):
                with self.subTest(name=name, what=what), self.assertRaisesRegex(MagicFarkasGuardError, "each once"):
                    validate_named_magic_state(name, **{**spec, "vertices": bad})

    def test_named_magic_state_rejects_another_state_only(self) -> None:
        states = self._named_states()
        zero = tuple(int(set(pauli_index_to_label(i, 3)) <= {"I", "Z"}) for i in range(63))
        for name, change in (
            ("|CCZ>", {"target_num": zero, "target_den": 1}),  # |000>
            ("|H>", {"target_num": ((0, 1), (0, 1), (0, 0))}),  # (X + Y)/sqrt(2)
            ("|T>", {"d": 2}),
            ("|Strange>", {"target_num": states["|Strange>"]["vertices"][0]}),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(MagicFarkasGuardError, "different state"):
                validate_named_magic_state(name, **{**states[name], **change})


    def test_split_implication_valid_passes(self) -> None:
        lem_ok, main_ok, _, _ = _tiny_split_closures()
        out = validate_split_implication_closures(lem_ok, "lem_ok", main_ok, "main_ok")
        self.assertTrue(out["modus_ponens_valid"])
        out2 = validate_split_implication_closures(
            lem_ok,
            "lem_ok",
            main_ok,
            "main_ok",
            expected_conclusion_cone_sha256=out["conclusion_cone_sha256"],
        )
        self.assertEqual(out2["conclusion_cone_sha256"], out["conclusion_cone_sha256"])

    def test_split_implication_rejects_dependent_arrow_only(self) -> None:
        lem_ok, _, _, main_dep = _tiny_split_closures()
        with self.assertRaisesRegex(MagicFarkasGuardError, "depends on its premise binder"):
            validate_split_implication_closures(lem_ok, "lem_ok", main_dep, "main_dep")

    def test_split_implication_rejects_premise_mismatch_only(self) -> None:
        _, main_ok, lem_other, _ = _tiny_split_closures()
        with self.assertRaisesRegex(MagicFarkasGuardError, "does not match premise"):
            validate_split_implication_closures(lem_other, "lem_other", main_ok, "main_ok")

    def test_split_implication_rejects_conclusion_drift_only(self) -> None:
        lem_ok, main_ok, _, _ = _tiny_split_closures()
        with self.assertRaisesRegex(MagicFarkasGuardError, "drifted from pinned cone"):
            validate_split_implication_closures(
                lem_ok,
                "lem_ok",
                main_ok,
                "main_ok",
                expected_conclusion_cone_sha256="0" * 64,
            )

    def test_valid_split_receipt_passes(self) -> None:
        validate_magic_cert_receipt(_valid_split_receipt())

    def test_split_receipt_rejects_premise_cone_mismatch_only(self) -> None:
        rec = _valid_split_receipt()
        rec["primal_dual_ccz_3q"]["split_linkage"]["premise_cone_sha256"] = "c" * 64
        with self.assertRaisesRegex(MagicFarkasGuardError, "premise cone hash mismatch"):
            validate_magic_cert_receipt(rec)

    def test_split_receipt_rejects_conclusion_cone_mismatch_only(self) -> None:
        rec = _valid_split_receipt()
        rec["primal_dual_ccz_3q"]["split_linkage"]["conclusion_cone_sha256"] = "d" * 64
        with self.assertRaisesRegex(MagicFarkasGuardError, "conclusion cone hash mismatch"):
            validate_magic_cert_receipt(rec)


class TestMagicPolytopeCampaign(unittest.TestCase):
    def test_ccz_split_cic0_exact_conclusion_and_mutants_stdlib_only(self) -> None:
        ccz = ccz_3q_orbits_and_sparse_primal()
        el_orb = _elaborate_magic_cic0(
            render_ccz_lower_orbits_cic0_source("cert_magic_3q_ccz_rom_lower_orbits", ccz),
            theory_files=CCZ_SYMM_THEORY_FILES,
        )
        el_low = _elaborate_magic_cic0(
            render_ccz_lower_cic0_source("cert_magic_3q_ccz_rom_lower", ccz),
            theory_files=CCZ_SYMM_THEORY_FILES,
        )
        orb_nd = _deaccelerate_nat_ops_ndjson(
            export_closure(el_orb.env, ["MagicFarkas.cert_magic_3q_ccz_rom_lower_orbits"])
        )
        low_nd = _deaccelerate_nat_ops_ndjson(
            export_closure(el_low.env, ["MagicFarkas.cert_magic_3q_ccz_rom_lower"])
        )
        link = validate_split_implication_closures(
            orb_nd,
            "MagicFarkas.cert_magic_3q_ccz_rom_lower_orbits",
            low_nd,
            "MagicFarkas.cert_magic_3q_ccz_rom_lower",
            expected_conclusion_cone_sha256=CCZ_LOWER_EXACT_CONCLUSION_CONE_SHA256,
        )
        self.assertTrue(link["modus_ponens_valid"])
        self.assertEqual(link["conclusion_cone_sha256"], CCZ_LOWER_EXACT_CONCLUSION_CONE_SHA256)
        # Tampered bound (9 -> 8) is rejected by BOTH split lemmas; tampered non-symmetric dual is rejected by orbits lemma.
        bad_bound = {**ccz, "dual_bound_abs": 8}
        bad_nonsym = {**ccz, "dual_y": (0, *ccz["dual_y"][1:])}
        for bad_src in (
            render_ccz_lower_orbits_cic0_source("mut_orb_bad_bound", bad_bound),
            render_ccz_lower_cic0_source("mut_low_bad_bound", bad_bound),
            render_ccz_lower_orbits_cic0_source("mut_orb_nonsym", bad_nonsym),
        ):
            with self.assertRaises(CicError):
                _elaborate_magic_cic0(bad_src, theory_files=CCZ_SYMM_THEORY_FILES)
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
            specs = default_magic_certificate_specs()[:3]  # 1q_T, 1q_H, 2q_CS; the exact certificates always come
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
            proved = {c["id"]: (c["kind"], c["full_rom_exact_label"], c["full_rom_exact_proved"]) for c in receipt["certificates"][3:]}
            self.assertEqual(proved, {
                "magic_2q_cs_exact_rom": ("strong_duality_exact_rom", "11/5", True),
                "magic_qutrit_strange_exact_rom": ("strong_duality_exact_rom", "3", True),
                "magic_3q_ccz_rom_lower_orbits": ("rom_lower_bound_orbits", "23/9", False),
                "magic_3q_ccz_rom_lower": ("rom_lower_bound", "23/9", False),
                "magic_3q_ccz_rom_attained": ("rom_attained", "23/9", False),
                "magic_1q_h_exact_rom": ("quad_strong_duality_exact_rom", "sqrt(2)", True),
                "magic_1q_t_exact_rom": ("quad_strong_duality_exact_rom", "sqrt(3)", True),
            })
            by_id = {c["id"]: c for c in receipt["certificates"]}
            self.assertLess(by_id["magic_3q_ccz_rom_lower_orbits"]["ndjson_raw_bytes"], 350_000)
            self.assertLess(by_id["magic_3q_ccz_rom_lower"]["ndjson_raw_bytes"], 550_000)
            self.assertEqual(
                receipt["primal_dual_ccz_3q"]["split_linkage"]["conclusion_cone_sha256"],
                CCZ_LOWER_EXACT_CONCLUSION_CONE_SHA256,
            )
            self.assertEqual(
                by_id["magic_3q_ccz_rom_attained"]["kernel_statement_and_type_cone_sha256"],
                "5f3a8a3fcb2029fc54bf7d8267f86bc230c17dbff6e9f86c5ec611b252d33e0a",
            )
            for cert in receipt["certificates"]:
                self.assertTrue(cert["kernel_proves_target"], cert["id"])
                self.assertEqual(cert["kernel_changed_builtins"], [], cert["id"])
                self.assertEqual(cert["axioms"], [], cert["id"])
            sd_cert = next(c for c in receipt["certificates"] if c["id"] == "magic_2q_cs_exact_rom")
            self.assertEqual(sd_cert["primal_support_vertices"], 10)
            self.assertEqual(sd_cert["axioms"], [])
            self.assertEqual(sd_cert["noetheron_flags"], 0)
            self.assertEqual(len(receipt["tamper_mutants"]), 8)
            self.assertTrue(all(m["rejected"] for m in receipt["tamper_mutants"]))
            self.assertEqual(receipt["primal_dual_cs_2q"]["support_vertices"], 10)
            pm_meas = receipt["peres_mermin_e3_benchmarks"]["measurements"]
            self.assertEqual(len(pm_meas), 2)
            self.assertEqual(len(receipt["qutrit_hudson_witness"]["lines"]), 12)
            self.assertEqual(receipt["qutrit_hudson_witness"]["strange_rom_value"], 3)


if __name__ == "__main__":
    unittest.main()
