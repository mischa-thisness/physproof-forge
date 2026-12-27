"""The verdict text, the trial ledger, the flags and the dry run of wave2/run_uv_sweep.py (needs numpy)."""
from __future__ import annotations

import json
import math
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy is not installed") from None

from wave2 import run_uv_sweep as sweep


def _result(model_id: str, log_b10: float, d_g: float = 1.5) -> dict:
    return {
        "model_id": model_id,
        "nautilus_1x": {"log_b10": log_b10, "d_g_anesthetic": d_g},
        "dynesty_1x": {"log_b10": log_b10},
        "two_sampler_drift_nats": 0.0,
        "two_sampler_gate_pass": True,
        "profile_dchi2": 1.0,
        "prior_decade_sweep": {
            "prior_0_1x_log_b10": 0.0,
            "prior_1_0x_log_b10": 0.0,
            "prior_10_0x_log_b10": 0.0,
            "sign_flip_detected": False,
        },
        "clean_room_mdl": {"delta_mdl_bsm_minus_sm": 1.0, "mdl_prefers": "SM_NULL"},
    }


def _card(null_log_b10: float, scores: dict[str, float], best: str, gate: dict) -> str:
    closure = {"elapsed_ms": 1.0, "raw_mib": 1.0, "gz_bytes": 1, "decls_checked": 1, "axioms": [], "gate_g1_wasm_pass": True}
    return sweep.render_uv_sweep_verdict_card(
        grammar_summary={"operator_class_count": 1, "elapsed_ms": 1.0},
        null_control_occam=_result("u1_lmu_ltau", null_log_b10),
        uv_results=[_result(m, v) for m, v in scores.items()],
        smelli_audit={"modes": [], "max_abs_dchi2_drift": 0.0, "modes_audited": 0, "elapsed_s": 0.0, "gate_k2_pass": True},
        neg_controls={
            "all_controls_pass": True,
            "mutant_light_lmu_ltau_wp20_pull_sigma": 3.4,
            "mutant_light_dirac_nur_nnu_pull_sigma": 34.0,
        },
        closures_manifest={
            "all_verified": True,
            "closures": [
                {"key": "theory_cert_mvw2_pilot", **closure},
                {"key": "theory_cert_uv_zprime_leptoquark", **closure},
            ],
        },
        cert2_pin={"cone_size": 1, "statement_and_defs_sha256": "0" * 64},
        attest_dry_run={"ok": True, "pple_files": []},
        best_model_id=best,
        trial_info={"cumulative_trials": 4, "look_elsewhere_penalty_nats": round(math.log(4), 5)},
        episode_outcome="sm_null_survived",
        first_unjustified_step="a test",
        saturation_state={"status": "active"},
        blind_review_gate=gate,
    )


NO_CLAIM = {"claims_non_null_discovery": False, "promotion_allowed": False, "gate_status": "not_required"}
HOLD = {"claims_non_null_discovery": True, "promotion_allowed": False, "gate_status": "hold"}


class TestVerdictCard(unittest.TestCase):
    def test_text_follows_the_numbers(self) -> None:
        card = _card(-0.5, {"scalar_lq_s3": 6.0, "u1_lmu_ltau": 0.2}, "scalar_lq_s3", HOLD)
        self.assertIn("0 false BSM hits (`PASS`)", card)
        self.assertIn("`SM_NULL` beats `u1_lmu_ltau`; not beaten: `scalar_lq_s3`.", card)
        self.assertIn("`scalar_lq_s3`, stands at `+4.6137 nats` (`>= +2.0 nats` Bayes threshold) with `d_G = 1.500`", card)
        self.assertIn("needs a blind review first: `HOLD`", card)

    def test_failed_null_control_and_no_claim(self) -> None:
        card = _card(5.0, {"scalar_lq_s3": 0.1, "u1_lmu_ltau": 0.2}, "u1_lmu_ltau", NO_CLAIM)
        self.assertIn("1 false BSM hit (`FAIL`)", card)
        self.assertNotIn("0 false BSM hits", card)
        self.assertIn("beats `scalar_lq_s3`, `u1_lmu_ltau`; not beaten: none.", card)
        self.assertIn("no blind review is needed", card)


class TestSweep(unittest.TestCase):
    def test_pilot_flags_follow_its_own_kernel_gate(self) -> None:
        manifest = {"closures": [{"key": "pilot", "gate_g1_wasm_pass": False}, {"key": "uv", "gate_g1_wasm_pass": True}]}
        self.assertEqual(sweep.cert_episode_flags(manifest, "pilot"), 0x0060)
        self.assertEqual(sweep.cert_episode_flags(manifest, "uv"), 0x0067)

    def test_second_sweep_into_the_same_folder_is_charged(self) -> None:
        class Stop(Exception):
            pass

        def panel(template, *_args, **_kwargs):
            res = _result(template.model_id, 1.0)
            res["nautilus_1x"].update(best_g_eff=0.1, best_m_tev=2.0, best_wet_4d=[0.0] * 4)
            return res

        ctx = types.SimpleNamespace(pdg_nnu_val=3.0, pdg_nnu_err=0.01)
        fakes = {
            "enumerate_smeft_dim6_basisgen": lambda: {"operator_class_count": 1, "elapsed_ms": 1.0},
            "build_mvw2_likelihood_context": lambda **_k: ctx,
            "build_quadratic_wet2d_response": lambda *_a, **_k: None,
            "uv_joint_loglike_batch": lambda *_a: [0.0],
            "uv_joint_loglike_scalar_exact_pyhf": lambda *_a: 0.0,
            "sm_null_joint_loglike": lambda *_a: 0.0,
            "run_uv_template_occam_panel": panel,
            "posthoc_smelli_uv_modes_audit": mock.Mock(side_effect=Stop),
        }
        with tempfile.TemporaryDirectory() as td, mock.patch.multiple(sweep, **fakes), mock.patch("builtins.print"):
            for _ in range(2):
                with self.assertRaises(Stop):
                    sweep.run_uv_sweep(physproof_repo=Path(td), physproof_live_repo=Path(td), out_dir=Path(td))
            ledger = json.loads((Path(td) / "uv_trials_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger["cumulative_trials"], 8)
        self.assertEqual(len({e["batch_id"] for e in ledger["entries"]}), 2)


def _live_repo() -> Path | None:
    live = Path(__file__).resolve().parents[2] / "physproof-live"
    return live if (live / "scripts" / "engine_attest.mjs").is_file() else None


@unittest.skipUnless(_live_repo() and sweep.shutil.which("node"), "needs node and physproof-live next to this repository")
class TestAttestDryRun(unittest.TestCase):
    def _run(self, epoch_id: int) -> dict:
        node = sweep.PpleShardNode(
            episode_id=1,
            node_id=0,
            parent_node_id=0xFFFFFFFF,
            summary="root",
            status_flags=1,
            score=0.0,
            elapsed_ms=1,
            digest_prefix=b"\0" * 16,
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shard.bin"
            path.write_bytes(sweep.encode_pple_v1_shard(epoch_id=epoch_id, nodes=[node])[0])
            return sweep.run_engine_attest_dry_run(physproof_live_repo=_live_repo(), closure_specs=[], pple_paths=[path])

    def test_accepts_a_shard_the_attestation_accepts(self) -> None:
        res = self._run(1)
        self.assertTrue(res["ok"])
        self.assertEqual([(f["file"], f["validate_pple_rc"]) for f in res["pple_files"]], [("shard.bin", 0)])

    def test_checks_closures_with_the_kernel(self) -> None:
        live = _live_repo()
        proofs = json.loads((live / "public" / "data" / "proofs.json").read_text(encoding="utf-8"))["proofs"]
        decl = next(p["decl"] for p in proofs if p["key"] == "falsifier_i3322_cic0")
        spec = live / "public" / "data" / "falsifier_i3322_cic0.ndjson.gz"
        pple = [live / "fixtures" / "engine.bin"]
        res = sweep.run_engine_attest_dry_run(physproof_live_repo=live, closure_specs=[(spec, decl)], pple_paths=pple)
        self.assertEqual([(c["file"], c["decl"]) for c in res["closures"]], [(spec.name, decl)])
        with self.assertRaisesRegex(RuntimeError, "nanoda_lib rejected No.such"):
            sweep.run_engine_attest_dry_run(physproof_live_repo=live, closure_specs=[(spec, "No.such")], pple_paths=pple)

    def test_refuses_an_epoch_the_attestation_refuses(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "epoch_id=123456789"):
            self._run(123456789)


if __name__ == "__main__":
    unittest.main()
