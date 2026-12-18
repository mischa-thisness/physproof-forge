"""Unit tests for Track 3 Overnight --execute Sidecar, CEGIS Crypto & Non-Local Lyapunov Discovery."""
from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest

from campaigns.fleet_arbiter import SharedFleetLedger, SlotPoolState
from campaigns.lyapunov_swingup_discovery import (
    emit_lean4_frontier_cert,
    load_embedded_frontier_bundle,
    run_lyapunov_swingup_replay,
    verify_acrobot_global_energy_pumping,
    verify_frontier_system_payload,
)
from campaigns.overnight_sidecar import (
    LocalGpuSnapshot,
    classify_desk_presence_payload,
    execute_bounded_night_shift,
)
from campaigns.rtx5090_cegis_crypto import (
    P61_PRIME,
    POLY1305_PRIME,
    _build_chacha20_candidate,
    _build_p61_program,
    _build_poly1305_program,
    _int_to_poly1305_limbs,
    execute_crypto_program,
    run_cegis_crypto_campaign,
    run_crypto_mutant_suite,
)
from guards.pple_receipt import find_pii_or_local_paths


def _sample_slots() -> tuple[SlotPoolState, ...]:
    return (
        SlotPoolState(slot="u1", authenticated=True, balance_cu=4989.0, active_sessions=("physproof-gut-pci",)),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=2498.5),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.9),
    )


def _away_desk():
    return classify_desk_presence_payload(
        {
            "ok": True,
            "proximity_state": "sleep_mode",
            "sleep_mode": True,
            "displays_asleep": True,
            "screen_locked": False,
            "paused": False,
            "idle_sec": 1800.0,
        }
    )


def _present_desk():
    return classify_desk_presence_payload(
        {
            "ok": True,
            "proximity_state": "present_at_desk",
            "sleep_mode": False,
            "displays_asleep": False,
            "screen_locked": False,
            "paused": False,
            "idle_sec": 1.0,
        }
    )


def _cool_gpu() -> LocalGpuSnapshot:
    return LocalGpuSnapshot(
        available=True,
        gpu_name="RTX 5090 Laptop GPU",
        used_vram_mib=2100.0,
        total_vram_mib=24463.0,
        temp_c=49.0,
        power_w=16.0,
        foreign_compute_vram_mib=0.0,
    )


class TestCegisCryptoSuperopt(unittest.TestCase):
    def test_cegis_crypto_all_3_primitives_and_3_isas_verified(self) -> None:
        receipt = run_cegis_crypto_campaign(vectors_per_primitive=1024)
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["kernel_authority"], 0)
        self.assertEqual(receipt["epistemic_class"], "candidate_for_class_a_kernel")
        self.assertTrue(receipt["rfc8439_quarter_round_verified"])
        self.assertEqual(len(receipt["kernels"]), 9)
        self.assertTrue(receipt["pple_v1"]["validated"])
        self.assertEqual(receipt["pple_v1"]["episode_count"], 9)

        for k in receipt["kernels"]:
            self.assertTrue(k["verified"], msg=f"Kernel failed: {k}")
            self.assertEqual(k["branch_count"], 0)
            self.assertEqual(k["secret_memory_accesses"], 0)
            self.assertEqual(k["var_latency_ops"], 0)
            self.assertGreater(k["insns_saved"], 0)
            self.assertEqual(k["vectors_verified"], 1024)

        # Verify exact adversarial cryptographic boundary vectors explicitly
        cc_arm = _build_chacha20_candidate("AArch64")
        self.assertEqual(
            execute_crypto_program(cc_arm, (0x11111111, 0x01020304, 0x9B8D6F43, 0x01234567)),
            (0xEA2A92F4, 0xCB1CF8CE, 0x4581472E, 0x5881C4BB),
        )
        poly_rv = _build_poly1305_program("RV64IM")
        self.assertEqual(execute_crypto_program(poly_rv, _int_to_poly1305_limbs(POLY1305_PRIME)), (0, 0, 0, 0, 0))
        self.assertEqual(execute_crypto_program(poly_rv, _int_to_poly1305_limbs((1 << 130) - 1)), (4, 0, 0, 0, 0))
        self.assertEqual(
            execute_crypto_program(poly_rv, _int_to_poly1305_limbs(POLY1305_PRIME - 1)),
            _int_to_poly1305_limbs(POLY1305_PRIME - 1),
        )
        p61_x86 = _build_p61_program("x86_64")
        self.assertEqual(execute_crypto_program(p61_x86, (P61_PRIME, P61_PRIME)), (0,))
        self.assertEqual(execute_crypto_program(p61_x86, (P61_PRIME - 1, P61_PRIME - 1)), (1,))
        self.assertEqual(find_pii_or_local_paths(json.dumps(receipt)), [])

    def test_cegis_crypto_mutant_suite_kills_all_mutants_including_branch_leak(self) -> None:
        report = run_crypto_mutant_suite()
        self.assertTrue(report["all_killed"])
        self.assertGreaterEqual(report["killed"], 5)
        self.assertEqual(report["survived"], 0)
        by_id = {m["mutant_id"]: m for m in report["mutants"]}
        self.assertTrue(by_id["branching_leak_injection"]["killed"])
        self.assertIn("secret_dependent_branch_forbidden", by_id["branching_leak_injection"]["reason"])
        self.assertTrue(by_id["wrong_mersenne_fold_carry"]["killed"])
        self.assertTrue(by_id["chacha_1bit_rotation_error"]["killed"])
        self.assertTrue(by_id["poly1305_off_by_one_modulus"]["killed"])
        self.assertTrue(by_id["secret_table_lookup_injection"]["killed"])


class TestNonLocalLyapunovDiscovery(unittest.TestCase):
    def test_acrobot_aff4_and_global_energy_replay_passes(self) -> None:
        report = run_lyapunov_swingup_replay(systems=("acrobot_hybrid4d",))
        self.assertTrue(report["ok"])
        acro = report["systems"]["acrobot_hybrid4d"]
        self.assertEqual(acro["leaf_count"], 981)
        self.assertTrue(acro["global_energy_pumping"]["ok"])
        self.assertEqual(acro["global_energy_pumping"]["tile_count"], 216)

    def test_embedded_frontier_lyapunov_aff4_and_aff6_replay_passes(self) -> None:
        report = run_lyapunov_swingup_replay()
        self.assertTrue(report["ok"], msg=f"Replay failed: {report}")
        self.assertEqual(report["kernel_authority"], 0)
        self.assertEqual(report["compute_pool"], "U2")
        self.assertGreater(report["total_leaves_verified"], 100)

        acro = report["systems"]["acrobot_hybrid4d"]
        self.assertTrue(acro["ok"])
        self.assertEqual(acro["dim"], 4)
        self.assertEqual(acro["out_dim"], 1)
        self.assertTrue(acro["spec_valid"])
        self.assertTrue(acro["ball_trap_ok"])
        self.assertTrue(acro["tree_verified"])
        self.assertTrue(acro["negative_controls"]["passive_u0_leaf_rejected"])
        self.assertTrue(acro["negative_controls"]["passive_u0_tree_rejected"])
        self.assertTrue(
            acro["negative_controls"]["bias_1lsb_minus_leaf_rejected"]
            or acro["negative_controls"]["bias_1lsb_plus_leaf_rejected"]
        )
        ep = acro["global_energy_pumping"]
        self.assertIsNotNone(ep)
        self.assertTrue(ep["ok"])
        self.assertTrue(ep["handoff_inside_upright_basin"])
        self.assertTrue(ep["passive_u0_rejected"])
        self.assertTrue(ep["gain_1lsb_tamper_rejected"])

        toff = report["systems"]["toffoli3q6d"]
        self.assertTrue(toff["ok"])
        self.assertEqual(toff["dim"], 6)
        self.assertEqual(toff["out_dim"], 3)
        self.assertTrue(toff["spec_valid"])
        self.assertTrue(toff["ball_trap_ok"])
        self.assertTrue(toff["tree_verified"])
        self.assertTrue(toff["negative_controls"]["passive_u0_leaf_rejected"])
        self.assertTrue(toff["negative_controls"]["passive_u0_tree_rejected"])
        self.assertTrue(
            toff["negative_controls"]["bias_1lsb_minus_leaf_rejected"]
            or toff["negative_controls"]["bias_1lsb_plus_leaf_rejected"]
        )
        self.assertEqual(find_pii_or_local_paths(json.dumps(report)), [])

    def test_lyapunov_weakened_margin_1lsb_bypass_fails_closed(self) -> None:
        bundle = load_embedded_frontier_bundle()
        weakened = copy.deepcopy(bundle["systems"]["acrobot_hybrid4d"])
        # Weaken eta_q20 to 1 so 1-LSB bias tamper is no longer rejected on tightest leaf
        weakened["eta_q20"] = 1
        res = verify_frontier_system_payload(weakened)
        self.assertFalse(res["ok"])
        self.assertTrue(any("1lsb_tamper_not_rejected" in v for v in res["violations"]))

        # Also check Stage A global energy pumping negative controls explicitly
        ecert = bundle["systems"]["acrobot_hybrid4d"]["global_energy_pumping"]
        self.assertFalse(verify_acrobot_global_energy_pumping(ecert, passive_u0=True)["ok"])
        self.assertFalse(verify_acrobot_global_energy_pumping(ecert, tamper_gain_1lsb=True)["ok"])

    def test_lean4_frontier_cert_emission_is_zero_mathlib(self) -> None:
        bundle = load_embedded_frontier_bundle()
        for name, ns in (("acrobot_hybrid4d", "AcrobotHybrid4DCert"), ("toffoli3q6d", "Toffoli3Q6DCert")):
            src = emit_lean4_frontier_cert(bundle["systems"][name], include_full_tree_def=False)
            code_lines = "\n".join(
                ln for ln in src.splitlines()
                if not ln.lstrip().startswith("/-") and not ln.lstrip().startswith("--") and "Zero Mathlib" not in ln
            )
            self.assertTrue(src.startswith("import Init\n"))
            self.assertNotIn("import Mathlib", src)
            self.assertNotIn("Mathlib", code_lines)
            self.assertNotIn("sorry", code_lines)
            self.assertNotIn("native_decide", code_lines)
            self.assertIn(f"namespace PhysProof.NeuralControl.{ns}", src)
            self.assertIn(f"theorem {name}_1lsb_tamper_rejected", src)
            self.assertIn(f"theorem {name}_passive_u0_rejected", src)
            if name == "acrobot_hybrid4d":
                self.assertIn("theorem acrobot_global_energy_pumping_ok", src)
                self.assertIn("theorem acrobot_catch_handoff_ok", src)


class TestOvernightSidecarExecute(unittest.TestCase):
    def test_execute_refuses_fail_closed_when_unarmed(self) -> None:
        now_night = dt.datetime(2026, 12, 18, 2, 15, tzinfo=dt.timezone.utc)
        res = execute_bounded_night_shift(
            desk=_away_desk(),
            gpu=_cool_gpu(),
            slots=_sample_slots(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
            armed_by_human=False,
            execute_requested=True,
            crypto_vectors=256,
        )
        self.assertFalse(res["execution"]["executed"])
        self.assertFalse(res["execution"]["ok"])
        self.assertEqual(res["execution"]["status"], "REFUSED_UNARMED")
        self.assertEqual(res["execution"]["episodes"], [])
        self.assertFalse(res["autonomous_rsi_default_enabled"])
        self.assertEqual(res["kernel_authority"], 0)

    def test_execute_bounded_night_shift_runs_episodes_records_ledger_and_honors_present(self) -> None:
        now_night = dt.datetime(2026, 12, 18, 2, 15, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory(prefix="pp-sidecar-exec-") as td:
            ledger_p = Path(td) / "shared_cu_ledger.json"
            ledger = SharedFleetLedger(path=ledger_p)
            res = execute_bounded_night_shift(
                desk=_away_desk(),
                gpu=_cool_gpu(),
                slots=_sample_slots(),
                worktree_root="V:/forge-nightly/worktrees",
                now_local=now_night,
                armed_by_human=True,
                execute_requested=True,
                ledger=ledger,
                crypto_vectors=256,
                lyapunov_systems=("acrobot_hybrid4d",),
            )
            ex = res["execution"]
            self.assertTrue(ex["executed"])
            self.assertTrue(ex["ok"])
            self.assertEqual(ex["status"], "COMPLETED")
            self.assertEqual(ex["episodes_run"], 2)
            self.assertEqual(ex["episodes"][0]["episode_id"], "E1_rtx5090_cegis_crypto")
            self.assertEqual(ex["episodes"][1]["episode_id"], "E2_lyapunov_swingup_discovery")
            self.assertTrue(ex["pt_protopia_fair_share"]["ledger_persisted"])
            self.assertEqual(ex["pt_protopia_fair_share"]["physproof_guaranteed_cu_day"], 115.0)
            self.assertEqual(ex["pt_protopia_fair_share"]["pt_protopia_guaranteed_cu_day"], 50.0)
            self.assertTrue(ledger_p.is_file())
            self.assertEqual(find_pii_or_local_paths(json.dumps(res)), [])

            # When DeskPresence == PRESENT, local GPU subprocess MUST be skipped while stdlib verification succeeds
            res_present = execute_bounded_night_shift(
                desk=_present_desk(),
                gpu=_cool_gpu(),
                slots=_sample_slots(),
                worktree_root="V:/forge-nightly/worktrees",
                now_local=now_night,
                armed_by_human=True,
                execute_requested=True,
                ledger=SharedFleetLedger(),
                crypto_vectors=128,
                lyapunov_systems=("acrobot_hybrid4d",),
                local_gpu_cmd=["python", "-c", "print('should_not_run')"],
            )
            ex_p = res_present["execution"]
            self.assertTrue(ex_p["executed"])
            self.assertTrue(ex_p["ok"])
            self.assertFalse(ex_p["local_gpu_used"])
            self.assertTrue(ex_p["local_gpu_supervision"]["skipped"])


if __name__ == "__main__":
    unittest.main()
