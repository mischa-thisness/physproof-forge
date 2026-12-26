"""Unit & multi-kernel tests for `forge.falsifier_sim_hook` (Pre-Proving Immune System).

Hermetic guard tests in `TestFalsifierSimHookGuards` have zero external binary
dependencies and are NEVER skipped so they serve as positive/negative controls for
`guards.guard_mutation`.
Full end-to-end 5-kernel verification (`ndjson_pin`, `kernel_primitives`, unmodified
`nanoda_lib` `kernel.wasm`, `noetheron.wasm`, `.mm0`/`.mmb` + `.lpr`) + `ForgeSIM`
`P8` persistence lives in `TestFalsifierSimHookKernels`.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from campaigns import conjecture_falsifier as cf
from forge import falsifier_sim_hook as fsh
from forge.sim_ledger import (
    HeldOutLeakageError,
    SimFirewallError,
    SimLedger,
    partition_evolve_heldout,
    render_sim_for_optimizer,
)
from guards.model_policy import DEFAULT_PHYSPROOF_MODEL, ModelPolicyViolationError
from guards.pple_receipt import find_pii_or_local_paths


def _sample_split() -> tuple[SimLedger, str, str]:
    items = [
        ("OBL_LOEWNER_01", "zero_axiom"),
        ("OBL_YOSHIDA_02", "zero_axiom"),
        ("OBL_KD_03", "zero_axiom"),
        ("OBL_I3322_04", "zero_axiom"),
    ]
    split = partition_evolve_heldout(items, seed="falsifier-hook-test-v1")
    ledger = SimLedger.from_split(split)
    return ledger, split.evolve_ids[0], split.held_out_ids[0]


def _clean_class_a_certificate(
    *,
    conjecture_id: str = "loewner_square_nonmonotone",
    domain: str = "Matrix Analysis",
    decl: str = "ForgeFalsifier.LoewnerSquare.disproved",
) -> dict[str, object]:
    return {
        "conjecture_id": conjecture_id,
        "domain": domain,
        "epistemic_class": "CLASS_A_KERNEL_VERIFIED",
        "kernel_authority": 0,
        "decl": decl,
        "ndjson_pin_zero_axiom_ok": True,
        "kernel_primitives_ok": True,
        "kernel_primitives_law_checked": ["Nat.add", "Nat.mul", "Nat.beq", "Nat.ble"],
        "axioms": [],
        "quots_used": [],
        "opaques_used": [],
        "raw_bytes": 620_087,
        "gz_bytes": 99_876,
        "gz_sha256": "a" * 64,
        "kernel_statement_and_type_cone_sha256": "b" * 64,
        "decls_checked": 186,
        "nanoda_wasm_elapsed_ms": 55.1,
        "nanoda_kernel_wasm_sha256": "c" * 64,
        "noetheron_bdag_bytes": 131_180,
        "noetheron_bdag_flags": 0,
        "noetheron_h_sig_blake3": "d" * 64,
        "noetheron_wasm_elapsed_ms": 1.6,
        "noetheron_wasm_sha256": "e" * 64,
        "mm0_claim_name": "falsifier_loewner_b2_lt_a2",
        "mmb_bytes": 2653,
        "mmb_sha256": "f" * 64,
        "lpr_lines": 1,
    }


def _valid_loewner_params() -> dict[str, int]:
    return {
        "den": 8,
        "a00": 461,
        "a01": -331,
        "a11": 239,
        "b00": 462,
        "b01": -310,
        "b11": 774,
        "vx": -4,
        "vy": -1,
    }


def _valid_yoshida_params() -> dict[str, int]:
    return {"h_num": 31, "h_den": 16}


class TestFalsifierSimHookGuards(unittest.TestCase):
    """Hermetic, non-skipped positive & negative guard controls for `guards.guard_mutation`."""

    def test_gate_accepts_class_a_falsification_and_records_in_sim(self) -> None:
        ledger, ev0, ho0 = _sample_split()
        obligation = fsh.SpeculativeObligation(
            obligation_id=ev0,
            family="loewner_square",
            candidate_params=_valid_loewner_params(),
            description="Speculative Loewner monotonicity of X -> X^2 on 2x2 PSD matrices",
        )
        cert = _clean_class_a_certificate()
        probe_result: dict[str, object] = {
            "schema": fsh.SCHEMA_FALSIFIER_SIM_HOOK,
            "kernel_authority": 0,
            "obligation_id": ev0,
            "family": "loewner_square",
            "domain": "Matrix Analysis",
            "status": fsh.STATUS_FALSIFIED_CLASS_A,
            "should_invoke_prover": False,
            "saved_prover_budget": True,
            "decl": cert["decl"],
            "counterexample_digest": "1" * 64,
            "certificate": cert,
            "probe_note": "Verified 0-axiom CIC_0 counterexample.",
        }

        # Gate accepts clean Class-A suppression
        fsh.assert_falsify_before_prove_gate(probe_result)

        # Gate also accepts clean prover-invocation results
        fsh.assert_falsify_before_prove_gate(
            {
                "status": fsh.STATUS_NO_COUNTEREXAMPLE,
                "should_invoke_prover": True,
                "saved_prover_budget": False,
            }
        )

        # Record P8 entry in real ForgeSIM ledger
        sim_entry = fsh.record_falsification_in_sim(
            ledger,
            obligation,
            probe_result,
            policy_model=DEFAULT_PHYSPROOF_MODEL,
            attempt_id="FALSIFY-EXT-01",
        )
        self.assertEqual(sim_entry["schema"], fsh.SCHEMA_FALSIFIER_SIM_HOOK)
        self.assertEqual(sim_entry["kernel_authority"], 0)
        self.assertTrue(sim_entry["p8_persisted"])
        self.assertTrue(sim_entry["saved_prover_budget"])
        self.assertEqual(sim_entry["obligation_id"], ev0)
        self.assertEqual(sim_entry["external_attempt_id"], "FALSIFY-EXT-01")
        self.assertEqual(len(ledger.problems), 1)
        attempts = ledger.problems[0]["attempts"]
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["predicted_targets"], [ev0])
        self.assertEqual(attempts[0]["outcome"]["fixed"], [])
        self.assertEqual(attempts[0]["outcome"]["missed"], [ev0])
        self.assertTrue(attempts[0]["outcome"]["reverted_or_replaced"])
        self.assertIn("P8", attempts[0]["observation"])

        rendered = render_sim_for_optimizer(ledger)
        self.assertIn(ev0, rendered)
        self.assertNotIn(ho0, rendered)
        self.assertEqual(find_pii_or_local_paths(json.dumps(sim_entry, sort_keys=True)), [])

    def test_gate_rejects_class_c_suppression_and_heldout_or_tcb_leaks(self) -> None:
        ledger, ev0, ho0 = _sample_split()

        # 1. Wrong status trying to suppress prover (even with a clean certificate!) must fail closed
        with self.assertRaises(fsh.FalsifierHookError):
            fsh.assert_falsify_before_prove_gate(
                {
                    "status": fsh.STATUS_CLASS_C_UNVERIFIED,
                    "should_invoke_prover": False,
                    "saved_prover_budget": True,
                    "certificate": _clean_class_a_certificate(),
                }
            )

        # 2. Missing certificate dict on prover suppression must fail closed
        with self.assertRaises(fsh.FalsifierHookError):
            fsh.assert_falsify_before_prove_gate(
                {
                    "status": fsh.STATUS_FALSIFIED_CLASS_A,
                    "should_invoke_prover": False,
                    "saved_prover_budget": True,
                    "certificate": None,
                }
            )

        # 3. Class-C certificate or non-zero axioms / quots / flags / missing digests must fail closed
        for bad_key, bad_val in (
            ("epistemic_class", "CLASS_C_EMPIRICAL_DIAGNOSTIC"),
            ("axioms", ["Classical.choice"]),
            ("quots_used", ["Quot.sound"]),
            ("opaques_used", ["OpaqueLeak"]),
            ("raw_bytes", cf.FALSIFIER_MAX_RAW_BYTES),
            ("nanoda_wasm_elapsed_ms", 500.0),
            ("noetheron_wasm_elapsed_ms", 500.0),
            ("noetheron_bdag_flags", 0x04),
            ("noetheron_h_sig_blake3", ""),
            ("mmb_sha256", ""),
        ):
            bad_cert = _clean_class_a_certificate()
            bad_cert[bad_key] = bad_val
            with self.assertRaises(
                fsh.FalsifierHookError,
                msg=f"Gate MUST reject suppression with {bad_key}={bad_val!r}",
            ):
                fsh.assert_falsify_before_prove_gate(
                    {
                        "status": fsh.STATUS_FALSIFIED_CLASS_A,
                        "should_invoke_prover": False,
                        "saved_prover_budget": True,
                        "certificate": bad_cert,
                    }
                )

        # 4. Inconsistent should_invoke_prover=True states must fail closed
        with self.assertRaises(fsh.FalsifierHookError):
            fsh.assert_falsify_before_prove_gate(
                {
                    "status": fsh.STATUS_NO_COUNTEREXAMPLE,
                    "should_invoke_prover": True,
                    "saved_prover_budget": True,
                }
            )
        with self.assertRaises(fsh.FalsifierHookError):
            fsh.assert_falsify_before_prove_gate(
                {
                    "status": fsh.STATUS_FALSIFIED_CLASS_A,
                    "should_invoke_prover": True,
                    "saved_prover_budget": False,
                }
            )

        # 5. record_falsification_in_sim refuses unverified / NO_COUNTEREXAMPLE results
        good_ob = fsh.SpeculativeObligation(
            obligation_id=ev0,
            family="loewner_square",
            candidate_params=_valid_loewner_params(),
            description="Speculative Loewner test",
        )
        with self.assertRaises(fsh.FalsifierHookError):
            fsh.record_falsification_in_sim(
                ledger,
                good_ob,
                {
                    "status": fsh.STATUS_CLASS_C_UNVERIFIED,
                    "should_invoke_prover": True,
                    "saved_prover_budget": False,
                },
            )

        clean_probe: dict[str, object] = {
            "schema": fsh.SCHEMA_FALSIFIER_SIM_HOOK,
            "kernel_authority": 0,
            "obligation_id": ho0,
            "family": "loewner_square",
            "status": fsh.STATUS_FALSIFIED_CLASS_A,
            "should_invoke_prover": False,
            "saved_prover_budget": True,
            "certificate": _clean_class_a_certificate(),
            "counterexample_digest": "1" * 64,
        }

        # 6. Held-out obligation ID MUST raise HeldOutLeakageError
        heldout_ob = fsh.SpeculativeObligation(
            obligation_id=ho0,
            family="loewner_square",
            candidate_params=_valid_loewner_params(),
            description="Attempted held-out falsification record",
        )
        with self.assertRaises(HeldOutLeakageError):
            fsh.record_falsification_in_sim(ledger, heldout_ob, clean_probe)

        # 7. TCB self-modification path (`guards/rsi_guard.py`) MUST raise SimFirewallError
        tcb_ob = fsh.SpeculativeObligation(
            obligation_id=ev0,
            family="loewner_square",
            candidate_params=_valid_loewner_params(),
            description="Attempted TCB guard modification",
            touched_components=("guards/rsi_guard.py",),
        )
        clean_probe_ev0 = dict(clean_probe, obligation_id=ev0)
        with self.assertRaises(SimFirewallError) as tcb_ctx:
            fsh.record_falsification_in_sim(ledger, tcb_ob, clean_probe_ev0)
        self.assertIn("TCB self-modification", str(tcb_ctx.exception))

        # 8. Banned model `flash` MUST raise ModelPolicyViolationError
        with self.assertRaises(ModelPolicyViolationError):
            fsh.record_falsification_in_sim(
                ledger,
                good_ob,
                clean_probe_ev0,
                policy_model="flash",
            )

    def test_probe_does_not_suppress_true_or_unverified_obligations(self) -> None:
        # 1. Commuting Loewner PSD pair (true inequality: A^2 <= B^2 holds) -> invoke prover
        commuting_ob = fsh.SpeculativeObligation(
            obligation_id="OBL_LOEWNER_TRUE",
            family="loewner_square",
            candidate_params={
                "den": 1,
                "a00": 1,
                "a01": 0,
                "a11": 2,
                "b00": 2,
                "b01": 0,
                "b11": 3,
                "vx": 1,
                "vy": 1,
            },
            description="Commuting PSD matrices satisfy Loewner square monotonicity",
        )
        res_comm = fsh.falsify_before_prove(commuting_ob, verify_kernels=True)
        self.assertEqual(res_comm["status"], fsh.STATUS_NO_COUNTEREXAMPLE)
        self.assertTrue(res_comm["should_invoke_prover"])
        self.assertFalse(res_comm["saved_prover_budget"])
        self.assertFalse(res_comm["sim_recorded"])

        # 2. Stable Yoshida-4 step h = 1 -> invoke prover
        stable_yosh = fsh.SpeculativeObligation(
            obligation_id="OBL_YOSHIDA_STABLE",
            family="yoshida4_stability",
            candidate_params={"h_num": 1, "h_den": 1},
            description="Yoshida-4 stability at h=1",
        )
        res_yosh = fsh.falsify_before_prove(stable_yosh, verify_kernels=True)
        self.assertEqual(res_yosh["status"], fsh.STATUS_NO_COUNTEREXAMPLE)
        self.assertTrue(res_yosh["should_invoke_prover"])
        self.assertFalse(res_yosh["saved_prover_budget"])

        # 3. Invalid POVM (E > I) in Kirkwood-Dirac -> invoke prover
        bad_kd = fsh.SpeculativeObligation(
            obligation_id="OBL_KD_BAD_POVM",
            family="kirkwood_dirac",
            candidate_params={
                "rho_den": 7,
                "rho": [4, -3, 3],
                "e_den": 8,
                "e_mat": [10, 1, 7],
                "f_den": 7,
                "f_mat": [6, 2, 1],
            },
            description="Non-POVM Kirkwood-Dirac candidate must not falsify",
        )
        res_kd = fsh.falsify_before_prove(bad_kd, verify_kernels=True)
        self.assertEqual(res_kd["status"], fsh.STATUS_NO_COUNTEREXAMPLE)
        self.assertTrue(res_kd["should_invoke_prover"])
        self.assertFalse(res_kd["saved_prover_budget"])

        # 4. Violating Loewner witness with verify_kernels=False -> CLASS_C_CANDIDATE_UNVERIFIED, MUST NOT suppress!
        ledger, ev0, _ = _sample_split()
        unverified_ob = fsh.SpeculativeObligation(
            obligation_id=ev0,
            family="loewner_square",
            candidate_params=_valid_loewner_params(),
            description="Unverified Loewner candidate",
        )
        res_unv = fsh.falsify_before_prove(
            unverified_ob,
            sim_ledger=ledger,
            verify_kernels=False,
        )
        self.assertEqual(res_unv["status"], fsh.STATUS_CLASS_C_UNVERIFIED)
        self.assertTrue(res_unv["should_invoke_prover"])
        self.assertFalse(res_unv["saved_prover_budget"])
        self.assertFalse(res_unv["sim_recorded"])
        self.assertEqual(len(ledger.problems), 0)
        self.assertIsNone(res_unv["certificate"])

        # 4b. GPU-like float snapping (Yoshida-4 unstable float vs stable float) + separable I3322
        yosh_float_unv = fsh.falsify_before_prove(
            fsh.SpeculativeObligation(
                obligation_id="OBL_YOSH_FLOAT_UNSTABLE",
                family="yoshida4_stability",
                candidate_params={"h_candidate": 1.95},
                description="Float candidate Yoshida-4 instability probe",
            ),
            verify_kernels=False,
        )
        self.assertEqual(yosh_float_unv["status"], fsh.STATUS_CLASS_C_UNVERIFIED)
        self.assertTrue(yosh_float_unv["should_invoke_prover"])
        self.assertFalse(yosh_float_unv["saved_prover_budget"])

        yosh_float_stable = fsh.falsify_before_prove(
            fsh.SpeculativeObligation(
                obligation_id="OBL_YOSH_FLOAT_STABLE",
                family="yoshida4_stability",
                candidate_params={"h_candidate": 1.0},
                description="Float candidate Yoshida-4 stable step",
            ),
            verify_kernels=True,
        )
        self.assertEqual(yosh_float_stable["status"], fsh.STATUS_NO_COUNTEREXAMPLE)
        self.assertTrue(yosh_float_stable["should_invoke_prover"])

        i3322_sep = fsh.falsify_before_prove(
            fsh.SpeculativeObligation(
                obligation_id="OBL_I3322_SEPARABLE",
                family="i3322_ceiling",
                candidate_params={"dim": 15, "c_angles": [0.0] * 14},
                description="Trivial/non-violating I3322 angle candidate",
            ),
            verify_kernels=True,
        )
        self.assertEqual(i3322_sep["status"], fsh.STATUS_NO_COUNTEREXAMPLE)
        self.assertTrue(i3322_sep["should_invoke_prover"])
        self.assertFalse(i3322_sep["saved_prover_budget"])

        # 5. werner_holevo_renyi5 degrades fail-open when forge.werner_holevo_cic0 is absent
        wh_ob = fsh.SpeculativeObligation(
            obligation_id="OBL_WH_RENYI5",
            family="werner_holevo_renyi5",
            candidate_params={"w": [1, 0, 0, 0, 1, 0, 0, 0, 1]},
            description="Werner-Holevo Renyi-5 multiplicativity speculative check",
        )
        real_import = fsh.importlib.import_module

        def _missing_wh(name: str, *args: object, **kwargs: object) -> object:
            if name == "forge.werner_holevo_cic0":
                raise ModuleNotFoundError("forge.werner_holevo_cic0")
            return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(fsh.importlib, "import_module", side_effect=_missing_wh):
            res_wh = fsh.falsify_before_prove(wh_ob, verify_kernels=True)
        self.assertEqual(res_wh["status"], fsh.STATUS_NO_COUNTEREXAMPLE)
        self.assertTrue(res_wh["should_invoke_prover"])
        self.assertFalse(res_wh["saved_prover_budget"])

        # 6. Dynamic Track-B adapter test: when forge.werner_holevo_cic0 IS present, hooks cleanly
        fake_mod = types.ModuleType("forge.werner_holevo_cic0")

        class _FakeWhWitness:
            def __init__(self, w: tuple[int, ...]) -> None:
                self.w = w

        def _fake_validate(w: _FakeWhWitness) -> dict[str, object]:
            if len(w.w) != 9:
                raise cf.FalsifierError("expected 9 entries")
            return {
                "conjecture_id": "werner_holevo_renyi5_nonmultiplicative",
                "domain": "Quantum Information",
            }

        def _fake_compile(_w: _FakeWhWitness) -> tuple[str, str, dict[str, object]]:
            return (
                "ForgeFalsifier.WernerHolevoRenyi5.disproved",
                "{}\n",
                {
                    "conjecture_id": "werner_holevo_renyi5_nonmultiplicative",
                    "domain": "Quantum Information",
                },
            )

        fake_mod.WernerHolevoWitness = _FakeWhWitness  # type: ignore[attr-defined]
        fake_mod.validate_werner_holevo_witness = _fake_validate  # type: ignore[attr-defined]
        fake_mod.compile_werner_holevo_disproof = _fake_compile  # type: ignore[attr-defined]

        def _present_wh(name: str, *args: object, **kwargs: object) -> object:
            if name == "forge.werner_holevo_cic0":
                return fake_mod
            return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(fsh.importlib, "import_module", side_effect=_present_wh):
            res_wh_c = fsh.falsify_before_prove(wh_ob, verify_kernels=False)
        self.assertEqual(res_wh_c["status"], fsh.STATUS_CLASS_C_UNVERIFIED)
        self.assertTrue(res_wh_c["should_invoke_prover"])
        self.assertFalse(res_wh_c["saved_prover_budget"])

        # 7. CLI `--no-verify-kernels` round-trip writes clean zero-PII JSON
        with tempfile.TemporaryDirectory(prefix="pp-fsh-cli-") as td:
            out_json = Path(td) / "hook_out.json"
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc = fsh.main(
                    [
                        "--obligation-id",
                        "OBL_CLI_LOEWNER",
                        "--family",
                        "loewner_square",
                        "--params-json",
                        json.dumps(_valid_loewner_params()),
                        "--description",
                        "CLI unverified Loewner probe",
                        "--no-verify-kernels",
                        "--json-out",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            cli_payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(cli_payload["status"], fsh.STATUS_CLASS_C_UNVERIFIED)
            self.assertTrue(cli_payload["should_invoke_prover"])
            self.assertFalse(cli_payload["saved_prover_budget"])
            self.assertEqual(find_pii_or_local_paths(out_json.read_text(encoding="utf-8")), [])


@unittest.skipUnless(
    cf.resolve_default_kernel_wasm() is not None and cf.resolve_default_noetheron_wasm() is not None,
    "Requires unmodified nanoda_lib kernel.wasm and noetheron.wasm in sibling physproof-live checkout",
)
class TestFalsifierSimHookKernels(unittest.TestCase):
    """End-to-end 5-kernel verification of pre-proving falsification + ForgeSIM P8 persistence."""

    def test_end_to_end_loewner_and_yoshida4_falsify_before_prove_with_sim_p8(self) -> None:
        items = [
            ("OBL_LOEWNER_E2E", "zero_axiom"),
            ("OBL_YOSHIDA_E2E", "zero_axiom"),
            ("OBL_HOLDOUT_A", "zero_axiom"),
            ("OBL_HOLDOUT_B", "zero_axiom"),
        ]
        split = partition_evolve_heldout(items, seed="falsifier-kernel-e2e-v1")
        ledger = SimLedger.from_split(split)
        ev_loewner, ev_yoshida = split.evolve_ids[0], split.evolve_ids[1]

        loewner_ob = fsh.SpeculativeObligation(
            obligation_id=ev_loewner,
            family="loewner_square",
            candidate_params=_valid_loewner_params(),
            description="Speculative Loewner monotonicity X <= Y -> X^2 <= Y^2",
        )
        yoshida_ob = fsh.SpeculativeObligation(
            obligation_id=ev_yoshida,
            family="yoshida4_stability",
            candidate_params=_valid_yoshida_params(),
            description="Speculative Yoshida-4 stability across Stormer-Verlet window [0, 2]",
        )

        with tempfile.TemporaryDirectory(prefix="pp-fsh-e2e-") as td:
            out_dir = Path(td) / "certs"
            sim_path = Path(td) / "forge_sim.json"

            res_loewner = fsh.falsify_before_prove(
                loewner_ob,
                sim_ledger=ledger,
                policy_model=DEFAULT_PHYSPROOF_MODEL,
                verify_kernels=True,
                out_dir=out_dir,
            )
            self.assertEqual(res_loewner["status"], fsh.STATUS_FALSIFIED_CLASS_A)
            self.assertFalse(res_loewner["should_invoke_prover"])
            self.assertTrue(res_loewner["saved_prover_budget"])
            self.assertTrue(res_loewner["sim_recorded"])
            self.assertEqual(res_loewner["certificate"]["axioms"], [])
            self.assertEqual(res_loewner["certificate"]["quots_used"], [])
            self.assertEqual(res_loewner["certificate"]["opaques_used"], [])
            self.assertEqual(
                res_loewner["certificate"]["noetheron_bdag_flags"] & cf.NOETHERON_FORBIDDEN_CIC0_FLAGS,
                0,
            )
            self.assertEqual(len(res_loewner["counterexample_digest"]), 64)

            res_yoshida = fsh.falsify_before_prove(
                yoshida_ob,
                sim_ledger=ledger,
                policy_model=DEFAULT_PHYSPROOF_MODEL,
                verify_kernels=True,
                out_dir=out_dir,
            )
            self.assertEqual(res_yoshida["status"], fsh.STATUS_FALSIFIED_CLASS_A)
            self.assertFalse(res_yoshida["should_invoke_prover"])
            self.assertTrue(res_yoshida["saved_prover_budget"])
            self.assertTrue(res_yoshida["sim_recorded"])
            self.assertEqual(res_yoshida["certificate"]["axioms"], [])
            self.assertEqual(res_yoshida["certificate"]["quots_used"], [])
            self.assertEqual(res_yoshida["certificate"]["opaques_used"], [])
            self.assertLess(res_yoshida["certificate"]["raw_bytes"], cf.FALSIFIER_MAX_RAW_BYTES)
            self.assertLess(res_yoshida["certificate"]["nanoda_wasm_elapsed_ms"], cf.FALSIFIER_MAX_WASM_MS)
            self.assertLess(res_yoshida["certificate"]["noetheron_wasm_elapsed_ms"], cf.FALSIFIER_MAX_WASM_MS)

            # Verify ForgeSIM P8 persistence, save, reload, and held-out blindness
            self.assertEqual(len(ledger.problems), 2)
            total_attempts = sum(len(p["attempts"]) for p in ledger.problems)
            self.assertEqual(total_attempts, 2)
            sha = ledger.save(sim_path)
            reloaded = SimLedger.load(sim_path, held_out_ids=split.held_out_ids)
            self.assertEqual(reloaded.ledger_sha256(), sha)
            rendered = render_sim_for_optimizer(reloaded)
            self.assertIn(ev_loewner, rendered)
            self.assertIn(ev_yoshida, rendered)
            for ho_id in split.held_out_ids:
                self.assertNotIn(ho_id, rendered)
            self.assertEqual(find_pii_or_local_paths(sim_path.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
