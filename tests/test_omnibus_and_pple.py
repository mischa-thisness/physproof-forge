"""Unit tests for campaigns/pple_fixtures.py and campaigns/omnibus_extractor.py."""
from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from campaigns.omnibus_extractor import (
    MAX_LAB_CAMPAIGNS_GZ_BYTES,
    MAX_LAB_OMNIBUS_GZ_BYTES,
    MAX_LAB_V2_GZ_BYTES,
    classify_containment_and_padding,
    emit_three_lab_v2_shards,
    eval_lean_numeric_expr,
    parse_lean_interval_bound,
)
from campaigns.pple_fixtures import (
    CERT1_REL_PATH,
    CERT2_REL_PATH,
    CONTRACT_REL_PATH,
    EPOCH4_ID,
    Epoch4ClassAClosure,
    Epoch4ClassCReceipt,
    Epoch4NegativeControlNode,
    PpleEpoch4Error,
    build_epoch4_pple_v1_bundle,
    decode_pple_v1_index_bytes,
    emit_epoch4_pple_fixtures,
    emit_pple_fixtures_from_repo,
    generate_split_pple_v1_fixtures,
)
from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    PpleCell,
    PpleEpisode,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
)
from wave2.uv_models import validate_pple_v1_shard_bytes


def _make_synthetic_epoch3_engine_bin() -> bytes:
    """Build a valid deterministic 31-episode Epoch 1-3 base engine.bin for hermetic tests."""
    episodes = []
    for eid in range(1, 32):
        epoch = 1 if eid <= 6 else (2 if eid <= 21 else 3)
        episodes.append(
            PpleEpisode(
                episode_id=eid,
                timestamp_ms=1797215995000 + eid * 1000,
                epoch_id=epoch,
                target=f"Synthetic.Epoch{epoch}.Ep{eid}",
                flags=0x0067,
                cu_consumed=0.0,
                commit_or_pin_sha256=hashlib.sha256(f"ep:{eid}".encode("utf-8")).digest(),
            )
        )
    cells = [
        PpleCell(
            cell_id=0,
            best_episode_idx=30,
            fitness_score=1.0,
            novelty_score=0.95,
            label="epoch3-base-cell",
            layer_mask=0x0040,
            updated_ms=1797216030000,
        )
    ]
    raw, _tip = encode_pple_v1_index(episodes, cells)
    return raw


def _locate_live_edge_wasm_and_epoch3() -> tuple[Path | None, Path | None]:
    parent = Path(__file__).resolve().parent.parent.parent
    for cand in (parent / "physproof-live", *sorted(parent.glob("*-physproof-live"))):
        ew = cand / "src" / "edge.wasm"
        eb = cand / "fixtures" / "engine.bin"
        if ew.is_file() and eb.is_file():
            return ew, eb
    return None, None


class TestPpleV1Fixtures(unittest.TestCase):
    def test_deterministic_split_pple_v1_generation_and_validation(self) -> None:
        c1 = hashlib.sha256(b"cert1-mvw2").hexdigest()
        c2 = hashlib.sha256(b"cert2-uv").hexdigest()
        sha = "f201518322ee8a034ebd7d8d2ac0b67d246d92c7"

        b1 = generate_split_pple_v1_fixtures(
            cert1_sha256=c1,
            cert2_sha256=c2,
            physproof_sha=sha,
        )
        b2 = generate_split_pple_v1_fixtures(
            cert1_sha256=c1,
            cert2_sha256=c2,
            physproof_sha=sha,
        )
        self.assertEqual(b1["engine_bin"], b2["engine_bin"])
        self.assertEqual(b1["engine_nodes_bin"], b2["engine_nodes_bin"])

        ok_idx, errs_idx = validate_pple_v1_index_bytes(b1["engine_bin"])
        self.assertTrue(ok_idx, errs_idx)
        ok_sh, errs_sh = validate_pple_v1_shard_bytes(b1["engine_nodes_bin"])
        self.assertTrue(ok_sh, errs_sh)

        self.assertEqual(b1["manifest"]["engine_bin"]["episodes"], 6)
        self.assertEqual(b1["manifest"]["engine_bin"]["cells"], 6)
        self.assertEqual(b1["manifest"]["engine_nodes_bin"]["nodes"], 10)
        self.assertEqual(b1["manifest"]["engine_nodes_bin"]["r2_target"], "engine/engine-nodes-1.bin")

        # Invalid SHA-256 must fail closed
        with self.assertRaises(ValueError):
            generate_split_pple_v1_fixtures(cert1_sha256="short", cert2_sha256=c2)

    def test_emit_pple_fixtures_from_synthetic_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "PhysProof"
            out_dir = Path(td) / "out"
            for rel, body in (
                (CONTRACT_REL_PATH, "def checkContract := true\n"),
                (CERT1_REL_PATH, "theorem mvw2 := rfl\n"),
                (CERT2_REL_PATH, "theorem uv := rfl\n"),
            ):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")

            manifest = emit_pple_fixtures_from_repo(
                physproof_repo=repo,
                out_dir=out_dir,
                physproof_sha="f201518322ee8a034ebd7d8d2ac0b67d246d92c7",
            )
            self.assertTrue((out_dir / "engine.bin").is_file())
            self.assertTrue((out_dir / "engine-nodes-1.bin").is_file())
            self.assertTrue((out_dir / "pple_fixtures_manifest.json").is_file())
            self.assertEqual(manifest["engine_bin"]["r2_target"], "engine/engine.bin")

    def test_epoch4_chaining_class_a_and_class_c_and_edge_wasm(self) -> None:
        base_bin = _make_synthetic_epoch3_engine_bin()
        base_dec = decode_pple_v1_index_bytes(base_bin)
        self.assertEqual(len(base_dec["episodes"]), 31)

        ca = Epoch4ClassAClosure(
            target="PhysProof.NeuralControl.Wave3FullLeafCert",
            closure_sha256=hashlib.sha256(b"wave3-full-leaf-cic0").hexdigest(),
            nanoda_proves_target=True,
            changed_builtins=(),
            noetheron_rc=0,
            noetheron_flags=0,
            layer=5,
            cu_consumed=1.25,
            fitness_score=1.0,
            novelty_score=0.99,
            cell_label="epoch4-wave3-full-leaf-cic0",
            elapsed_ms=145,
        )
        cc = Epoch4ClassCReceipt(
            target="PhysProofForge.Wave3.EmpiricalRemeasure:class_c_empirical_unverified_by_kernel",
            receipt_sha256=hashlib.sha256(b"empirical-remeasure-c2-c4").hexdigest(),
            trust_tier=REQUIRED_CLASS_C_TRUST_TIER,
            first_unjustified_step="Off-kernel FP64 likelihood & cosmological systematic model outside Lean kernel",
            layer=6,
            cu_consumed=2.40,
            fitness_score=0.42,
            novelty_score=0.88,
            cell_label="epoch4-empirical-remeasure-classC",
            elapsed_ms=890,
        )
        neg = Epoch4NegativeControlNode(
            summary="neg:mutant_tube_escape_and_desi_transpose_killed",
            score=-2.0,
            elapsed_ms=5,
            parent_node_id=1,
        )

        edge_wasm, live_epoch3_bin = _locate_live_edge_wasm_and_epoch3()
        bundle = build_epoch4_pple_v1_bundle(
            base_engine_bin_bytes=base_bin,
            class_a_closures=[ca],
            class_c_receipts=[cc],
            negative_control_nodes=[neg],
            edge_wasm_path=edge_wasm,
        )
        self.assertEqual(bundle["epoch_id"], EPOCH4_ID)
        ok_idx, errs_idx = validate_pple_v1_index_bytes(bundle["engine_bin"])
        self.assertTrue(ok_idx, errs_idx)
        ok_sh, errs_sh = validate_pple_v1_shard_bytes(bundle["engine_nodes_4_bin"])
        self.assertTrue(ok_sh, errs_sh)

        chained = decode_pple_v1_index_bytes(bundle["engine_bin"])
        self.assertEqual(len(chained["episodes"]), 33)
        self.assertEqual(chained["episodes"][31].episode_id, 32)
        self.assertEqual(chained["episodes"][31].epoch_id, 4)
        self.assertEqual(chained["episodes"][31].flags & 0x000F, 0x0007)
        self.assertEqual(chained["episodes"][32].episode_id, 33)
        self.assertEqual(chained["episodes"][32].epoch_id, 4)
        self.assertEqual(chained["episodes"][32].flags & 0x000F, 0x0005)
        self.assertEqual(bundle["manifest"]["engine_nodes_4_bin"]["r2_target"], "engine/engine-nodes-4.bin")
        self.assertEqual(bundle["manifest"]["engine_nodes_4_bin"]["nodes"], 4)
        if edge_wasm is not None:
            self.assertTrue(bundle["manifest"]["edge_wasm_validation"]["all_ok"])

        # When real physproof-live Epoch 1-3 fixture + edge.wasm exist, verify live chaining too!
        # Once physproof-live carries Epoch 4 itself, its file must be valid and must be refused as a base.
        live_bytes = live_epoch3_bin.read_bytes() if live_epoch3_bin is not None else b""
        if live_bytes and decode_pple_v1_index_bytes(live_bytes)["episodes"][-1].epoch_id > 3:
            ok_live, errs_live = validate_pple_v1_index_bytes(live_bytes)
            self.assertTrue(ok_live, errs_live)
            with self.assertRaisesRegex(PpleEpoch4Error, "must end at Epoch 3"):
                build_epoch4_pple_v1_bundle(base_engine_bin_bytes=live_bytes, class_a_closures=[ca])
        elif live_epoch3_bin is not None and edge_wasm is not None:
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td) / "epoch4"
                m_live = emit_epoch4_pple_fixtures(
                    base_engine_bin_path=live_epoch3_bin,
                    out_dir=out_dir,
                    class_a_closures=[ca],
                    class_c_receipts=[cc],
                    negative_control_nodes=[neg],
                    edge_wasm_path=edge_wasm,
                )
                self.assertEqual(m_live["base_epoch3_episode_count"], 31)
                self.assertEqual(m_live["epoch4_episode_ids"], [32, 33])
                self.assertTrue(m_live["edge_wasm_validation"]["all_ok"])
                self.assertTrue((out_dir / "engine.bin").is_file())
                self.assertTrue((out_dir / "engine-nodes-4.bin").is_file())

    def test_negative_epoch4_unverified_class_a_and_bad_class_c_and_wrong_base_rejected(self) -> None:
        base_bin = _make_synthetic_epoch3_engine_bin()
        good_sha = hashlib.sha256(b"good").hexdigest()

        # 1. Class A closure without `nanoda_proves_target=True` MUST fail closed
        with self.assertRaises(PpleEpoch4Error):
            build_epoch4_pple_v1_bundle(
                base_engine_bin_bytes=base_bin,
                class_a_closures=[
                    Epoch4ClassAClosure(
                        target="PhysProof.Unproved.Cert",
                        closure_sha256=good_sha,
                        nanoda_proves_target=False,
                    )
                ],
            )

        # 2. Class A closure with non-empty `changed_builtins` MUST fail closed
        with self.assertRaises(PpleEpoch4Error):
            build_epoch4_pple_v1_bundle(
                base_engine_bin_bytes=base_bin,
                class_a_closures=[
                    Epoch4ClassAClosure(
                        target="PhysProof.TamperedBuiltin.Cert",
                        closure_sha256=good_sha,
                        nanoda_proves_target=True,
                        changed_builtins=("Nat.add",),
                    )
                ],
            )

        # 3. Class C receipt with wrong trust_tier MUST fail closed
        with self.assertRaises(PpleEpoch4Error):
            build_epoch4_pple_v1_bundle(
                base_engine_bin_bytes=base_bin,
                class_c_receipts=[
                    Epoch4ClassCReceipt(
                        target="PhysProofForge.BadTier:class_c_empirical_unverified_by_kernel",
                        receipt_sha256=good_sha,
                        trust_tier="class_a_verified",
                        first_unjustified_step="Concrete off-kernel assumption",
                    )
                ],
            )

        # 4. Bool `noetheron_rc=False` or `noetheron_flags=False` (`False == 0`) MUST fail closed
        for bad_kwargs in ({"noetheron_rc": False}, {"noetheron_flags": False}):
            with self.subTest(bad_noetheron_bool=bad_kwargs):
                with self.assertRaises(PpleEpoch4Error):
                    build_epoch4_pple_v1_bundle(
                        base_engine_bin_bytes=base_bin,
                        class_a_closures=[
                            Epoch4ClassAClosure(
                                target="PhysProof.BoolNoeth.Cert",
                                closure_sha256=good_sha,
                                nanoda_proves_target=True,
                                **bad_kwargs,
                            )
                        ],
                    )

        # 5. Chaining Epoch 4 onto an Epoch 1 (6-episode) engine.bin MUST fail closed
        ep1_bundle = generate_split_pple_v1_fixtures(cert1_sha256=good_sha, cert2_sha256=good_sha)
        with self.assertRaises(PpleEpoch4Error):
            build_epoch4_pple_v1_bundle(
                base_engine_bin_bytes=ep1_bundle["engine_bin"],
                class_a_closures=[
                    Epoch4ClassAClosure(
                        target="PhysProof.Valid.Cert",
                        closure_sha256=good_sha,
                        nanoda_proves_target=True,
                    )
                ],
            )


class TestOmnibusExtractor(unittest.TestCase):
    def test_numeric_interval_and_containment_classification(self) -> None:
        self.assertAlmostEqual(eval_lean_numeric_expr("(137035999177 : ℝ) / 10 ^ 9") or 0.0, 137.035999177, places=9)
        self.assertAlmostEqual(eval_lean_numeric_expr("2 * Real.sqrt 2") or 0.0, 2.8284271247, places=7)

        b_icc = parse_lean_interval_bound("(Set.Icc (13703/100 : ℝ) (13704/100))")
        self.assertEqual(b_icc["kind"], "Icc")
        self.assertAlmostEqual(b_icc["lo"], 137.03)
        self.assertAlmostEqual(b_icc["hi"], 137.04)

        mode_sub, pad_wide = classify_containment_and_padding(
            value=137.035999177,
            uncertainty=2.1e-8,
            bound=b_icc,
        )
        self.assertEqual(mode_sub, "strict_subset")
        self.assertIsNotNone(pad_wide)
        self.assertGreater(pad_wide or 0.0, 200000.0)

        # Overlapping without full subset containment -> interval_overlap
        mode_ov, pad_ov = classify_containment_and_padding(
            value=10.0,
            uncertainty=2.0,
            bound={"kind": "Icc", "lo": 9.0, "hi": 11.0, "complement": False},
        )
        self.assertEqual(mode_ov, "interval_overlap")
        self.assertAlmostEqual(pad_ov or 0.0, 0.5)

        # One-sided bound -> strict_subset, padding_ratio=None
        b_ici = parse_lean_interval_bound("(Set.Ici (1 : ℝ))")
        self.assertEqual(b_ici["kind"], "Ici")
        mode_1, pad_1 = classify_containment_and_padding(value=5.0, uncertainty=1.0, bound=b_ici)
        self.assertEqual(mode_1, "strict_subset")
        self.assertIsNone(pad_1)

    def test_synthetic_omnibus_three_shard_emission_and_budgets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "PhysProof"
            val_dir = repo / "PhysProof" / "Validation"
            (val_dir / "CondensedMatter").mkdir(parents=True)
            (val_dir / "RawData").mkdir(parents=True)

            (val_dir / "CondensedMatter" / "SampleTest.lean").write_text(
                "namespace PhysProof\n"
                "def sample_tight : Measurement where\n"
                '  experimentName := "Tight Casimir ratio"\n'
                '  source := "Decca 2003"\n'
                '  doi := "10.1103/PhysRevLett.91.050402"\n'
                "  year := 2003\n"
                "  value := 1000 / 1000\n"
                "  uncertainty := 5 / 1000\n"
                "  dimension := Dimension.dimensionless\n\n"
                "def sample_wide : Measurement where\n"
                '  experimentName := "Wide alpha bracket"\n'
                '  source := "CODATA 2022"\n'
                '  doi := "10.1103/RevModPhys.97.025002"\n'
                "  year := 2022\n"
                "  value := 137035999177 / 1000000000\n"
                "  uncertainty := 21 / 1000000000\n"
                "  dimension := Dimension.dimensionless\n\n"
                "noncomputable instance : TestablePrediction TightTest where\n"
                "  theoreticalBound := Set.Icc (99 / 100) (101 / 100)\n"
                "  measurement := sample_tight\n\n"
                "noncomputable instance : TestablePrediction WideConditionalTest where\n"
                "  theoreticalBound := Set.Icc (13703 / 100) (13704 / 100)\n"
                "  measurement := sample_wide\n\n"
                "instance : PriorRegimeOf WideConditionalTest where\n"
                "  priorRegime := .ConditionalBranch\n"
                '  priorNote := "Dual-branch QED"\n'
                "end PhysProof\n",
                encoding="utf-8",
            )

            (val_dir / "RawData" / "BellBridge.lean").write_text(
                "namespace PhysProof.Validation.RawData.BellBridge\n"
                "def hensen2015Provenance : RawDatasetProvenance where\n"
                '  datasetId := "hensen2015"\n'
                "  trialCount := 245\n"
                "  dataReleaseTimestampUtc := 1445385600\n"
                "  zeroBundledRawData := true\n\n"
                "def hensen2015RawDataDischarge : RawDataDischarge where\n"
                "  provenance := hensen2015Provenance\n"
                "  causalStatus := CausalStatus.RetrospectiveCanonical\n"
                "  fixedHorizonPBound := 39175 / 1000000\n"
                "  anytimeVillePBound := 1910 / 10000\n"
                "end PhysProof.Validation.RawData.BellBridge\n",
                encoding="utf-8",
            )

            (val_dir / "Omnibus.lean").write_text(
                "namespace PhysProof\n"
                "noncomputable def validationChunk0 : List ValidatedPrediction :=\n"
                "  [\n"
                "    { Experiment := TightTest, consistent := tight_ok },\n"
                "    { Experiment := WideConditionalTest, consistent := wide_ok, priorRegime := .ConditionalBranch }\n"
                "  ]\n\n"
                "noncomputable def refutationRegistry : List RefutedBound :=\n"
                "  [\n"
                "    { datum := sample_tight, rivalBand := (Set.Icc (0 : ℝ) (1 / 2)), refuted := tight_refutes_half }\n"
                "  ]\n\n"
                "noncomputable def bandRegistry : List BandClaim :=\n"
                "  [\n"
                "    { datum := sample_tight, band := (Set.Icc (99 / 100) (101 / 100)), holds := tight_band_holds }\n"
                "  ]\n\n"
                "def rawValidationRegistry : List PhysProof.Validation.RawData.RawDataDischarge :=\n"
                "  [PhysProof.Validation.RawData.BellBridge.hensen2015RawDataDischarge]\n\n"
                "theorem validationRegistry_length : validationRegistry.length = 2 := by rfl\n"
                "theorem refutationRegistry_length : refutationRegistry.length = 1 := by rfl\n"
                "theorem bandRegistry_length : bandRegistry.length = 1 := by rfl\n"
                "theorem rawValidationRegistry_length : rawValidationRegistry.length = 1 := rfl\n"
                "end PhysProof\n",
                encoding="utf-8",
            )

            out_dir = Path(td) / "shards"
            metrics = emit_three_lab_v2_shards(
                physproof_repo=repo,
                out_dir=out_dir,
                physproof_sha="f201518322ee8a034ebd7d8d2ac0b67d246d92c7",
            )
            self.assertEqual(metrics["counts"]["predictions"], 2)
            self.assertEqual(metrics["counts"]["refutations"], 1)
            self.assertEqual(metrics["counts"]["bands"], 1)
            self.assertEqual(metrics["counts"]["raw_discharges"], 1)
            self.assertEqual(metrics["counts"]["padded_gt_10x"], 1)

            omn = json.loads((out_dir / "lab-omnibus.json").read_text(encoding="utf-8"))
            self.assertEqual(omn["schema"], "ppl-lab-omnibus-v1")
            p0, p1 = omn["predictions"]
            self.assertEqual(p0["containment_mode"], "strict_subset")
            self.assertAlmostEqual(p0["padding_ratio"], 2.0)
            # Nobody audited this entry: the regime is only the default of the Lean field.
            self.assertEqual(p0["prior_regime"], "UnauditedLegacy")
            self.assertEqual(p1["prior_regime"], "ConditionalBranch")
            self.assertGreater(p1["padding_ratio"], 200000.0)
            self.assertEqual(omn["raw_discharges"][0]["n_trials"], 245)
            self.assertEqual(omn["raw_discharges"][0]["etier"], 4)

            v2 = json.loads((out_dir / "lab-v2.json").read_text(encoding="utf-8"))
            camp = json.loads((out_dir / "lab-campaigns.json").read_text(encoding="utf-8"))
            for card in v2["campaign_cards"]:
                self.assertIn(card["etier"], (4, 5), card["id"])
                self.assertEqual(card["target_etier"], card["etier"], card["id"])
                self.assertIsNone(card["achieved_etier"], card["id"])
                self.assertIsNone(card["run_receipt"])
                self.assertIsNone(card["attestation_receipt"])
                self.assertTrue(card["status"].startswith("planned_"), card["id"])
                self.assertTrue(card["display_label"].startswith("TARGET etier="), card["id"])
            for card in v2["bridge_cards"]:
                self.assertEqual(card["etier"], 3, card["id"])
                self.assertEqual(card["target_etier"], 3, card["id"])
                self.assertIsNone(card["achieved_etier"], card["id"])
                self.assertFalse(card["kernel_checked"])
                self.assertEqual(card["lean_status"], "pending")
                self.assertEqual(card["lean_modules"], [])
                self.assertEqual(card["theorems"], [])
                self.assertEqual(card["status"], "planned_w1")
                self.assertEqual(card["negative_controls_status"], "planned")
                self.assertIn("LEAN PENDING", card["display_label"])
            for b in camp["bridges"]:
                self.assertTrue(b["kernel_scope"].startswith("PLANNED: "), b["id"])
            b3 = next(b for b in v2["bridge_cards"] if b["id"] == "B3")
            self.assertIn("8.02 Mass / 16 Curvature Decades", b3["title"])
            self.assertNotIn("9 Mass", b3["title"])
            b4 = next(b for b in v2["bridge_cards"] if b["id"] == "B4")
            self.assertIn("4.29 sigma P-ACT-LB2", b4["headline"])

            # The bridge only counts as merged when its Lean module is in the repository.
            b2_lean = val_dir / "ParticlePhysics" / "VudNeutronSuperallowedRatio.lean"
            b2_lean.parent.mkdir(parents=True)
            b2_lean.write_text(
                "theorem vud_neutron_superallowed_bridge_verdict : True := trivial\n"
                "assert_pure_kernel vud_neutron_superallowed_bridge_verdict\n",
                encoding="utf-8",
            )
            landed_dir = Path(td) / "landed"
            emit_three_lab_v2_shards(
                physproof_repo=repo,
                out_dir=landed_dir,
                physproof_sha="f201518322ee8a034ebd7d8d2ac0b67d246d92c7",
                run_receipts={"C1": "receipt-sha256-abc"},
                landed_bridges={"B2": ["PhysProof.Validation.ParticlePhysics.VudNeutronSuperallowedRatio"]},
            )
            v2l = json.loads((landed_dir / "lab-v2.json").read_text(encoding="utf-8"))
            c1 = next(c for c in v2l["campaign_cards"] if c["id"] == "C1")
            self.assertEqual((c1["etier"], c1["achieved_etier"], c1["status"]), (4, 4, "VERIFIED"))
            c3a = next(c for c in v2l["campaign_cards"] if c["id"] == "C3a")
            self.assertIsNone(c3a["achieved_etier"])
            b2 = next(b for b in v2l["bridge_cards"] if b["id"] == "B2")
            self.assertEqual(
                (b2["etier"], b2["achieved_etier"], b2["kernel_checked"], b2["lean_status"], b2["status"]),
                (3, 3, True, "merged", "merged_w1"),
            )
            self.assertTrue(len(b2["theorems"]) >= 1)
            b1 = next(b for b in v2l["bridge_cards"] if b["id"] == "B1")
            self.assertIsNone(b1["achieved_etier"])
            self.assertEqual(b1["lean_status"], "pending")

            for fname, limit in (
                ("lab-v2.json", MAX_LAB_V2_GZ_BYTES),
                ("lab-omnibus.json", MAX_LAB_OMNIBUS_GZ_BYTES),
                ("lab-campaigns.json", MAX_LAB_CAMPAIGNS_GZ_BYTES),
            ):
                raw = (out_dir / fname).read_bytes()
                self.assertLessEqual(len(gzip.compress(raw, compresslevel=9)), limit)


if __name__ == "__main__":
    unittest.main()
