# The Primitive Guard on All 126 Published Proof Files

> **Date:** 2026-12-22 · **Files:** `https://physproof.thisness.us/proofs.json`, exported by `lean4export 3.1.0` from Lean `v4.37.0` · **Kernel:** `nanoda_lib 0.4.33` (`kernel.wasm`) · **Compute:** one desktop CPU, `0 CU`

What this means, and what was changed to get here, is in [Section 5.1 of the receipt](lifted_closed_loop_theorems_receipt.md#51-a-closure-could-redefine-arithmetic).

- **SHA-256:** the first 12 digits of the hash of the compressed file, as downloaded.
- **Axioms:** how many of the three standard axioms (`propext`, `Classical.choice`, `Quot.sound`) the kernel reports.
- **First guard:** the verdict of the guard of 2026-12-21. *Strings* means that its check of string literals crashed the kernel. *Division* means that the proof needs fast division, remainders or left shifts, which that guard had switched off.
- **Kernel, With guard:** seconds for the kernel alone and for everything together. The guard's own part is Python. Up to 12 files ran at the same time, so one file alone is faster.
- `wave3_unstable_ctrl_cic0` went online after this run. It was tested on its own the same day.
- **After the last change of the guard, also on 2026-12-22** (names without their type, kernels built with overflow checks), all 127 files that were online by then passed again: the 126 below, unchanged, and `spectral_gap_tiles_iff_halts`. That run used the native `nanoda-verify` of `physproof-system`, so the times below are those of the first run.

| File | Theorem | SHA-256 | Axioms | First guard | Now | Kernel | With guard |
| :--- | :--- | :--- | :---: | :--- | :--- | ---: | ---: |
| `acrobot_hybrid4d_crown_e4` | `PhysProof.NeuralControl.KernelReplay.AcrobotHybrid4DCert.acrobot_hybrid4d_crown_e4_certificate` | `3ab30852342c` | 0 | rejected: division | accepted | 2.1 | 3.6 |
| `alpha_crown_beats_chord` | `PhysProof.NeuralControl.KernelReplay.alpha_zero_slope_beats_symmetric_chord_lower` | `108db0779e17` | 0 | rejected: division | accepted | 0.4 | 1.3 |
| `alpha_crown_wide_secant_ctrl` | `PhysProof.NeuralControl.KernelReplay.alpha_wide_interval_upper_sound_regression` | `c9a8cc1e83e3` | 0 | rejected: division | accepted | 0.5 | 1.6 |
| `alpha_recoil_tabletop_e4` | `PhysProof.Validation.RawData.AlphaRecoilTabletopCert.alpha_recoil_tabletop_e4_certificate` | `d3378066fbfa` | 0 | accepted | accepted | 0.4 | 1.0 |
| `bkt_bishop_reppy_consistent` | `PhysProof.bkt_bishop_reppy_universal_jump_consistent` | `685d29ba4cb4` | 3 | rejected: strings | accepted | 4.6 | 31.6 |
| `bkt_essential_singularity` | `PhysProof.Physics.CondensedMatter.BKTUniversalJump.bkt_essential_singularity_superalgebraic` | `9ba2135f73c2` | 3 | rejected: strings | accepted | 7.4 | 54.8 |
| `bkt_rg_hyperbola` | `PhysProof.Physics.CondensedMatter.BKTUniversalJump.kt_rg_hyperbola_invariant` | `2eb18468da38` | 3 | rejected: strings | accepted | 13.0 | 75.8 |
| `bkt_superfluid_nontrivial` | `PhysProof.Physics.CondensedMatter.BKTUniversalJump.ktSuperfluid_solves_rg_nontrivial` | `69bf2ad94831` | 3 | rejected: strings, division | accepted | 17.0 | 85.1 |
| `c2_lvk_kerr_area_e35` | `PhysProof.Validation.RawData.LvkKerrAreaCert.c2_lvk_kerr_area_e35_certificate` | `f3202ca043a6` | 0 | accepted | accepted | 0.3 | 0.7 |
| `c3a_cms_bg_free_e4` | `PhysProof.Validation.RawData.CmsDimuonBMinusLCert.c3a_cms_dimuon_bg_free_e4_certificate` | `c573659c2aaa` | 0 | rejected: division | accepted | 0.4 | 1.1 |
| `c3a_cms_drell_yan_e35` | `PhysProof.Validation.RawData.CmsDimuonBMinusLCert.c3a_cms_dimuon_drell_yan_e35_certificate` | `5c64d0684e60` | 0 | rejected: division | accepted | 0.4 | 1.1 |
| `c4_cosmology_ldlt_e35` | `PhysProof.Validation.RawData.CosmologyLDLCert.c4_cosmology_ldlt_e35_certificate` | `2c8f3bb9427a` | 0 | accepted | accepted | 0.3 | 0.9 |
| `c5_qpu_dual_sdp_e35` | `PhysProof.Validation.RawData.QpuShotCert.c5_qpu_dual_sdp_e35_certificate` | `72ce9bc6b5ba` | 0 | rejected: strings | accepted | 0.3 | 2.1 |
| `cartpole4d_crown_e4` | `PhysProof.NeuralControl.KernelReplay.CartPole4DCert.cartpole4d_crown_e4_certificate` | `661e22eb2957` | 0 | rejected: division | accepted | 1.1 | 2.2 |
| `cell_probe_cic0` | `PhysProof.Complexity.CellProbeCleanRoom0.cellProbe0_cleanState_certificate` | `291460638ad3` | 0 | accepted | accepted | 0.4 | 0.5 |
| `cmos0_all_six_mutants` | `PhysProofSoC.CmosMutants0.all_six_cmos_mutants_killed` | `bd322c1b4e8b` | 0 | accepted | accepted | 0.5 | 1.2 |
| `cmos0_buridan_no_go` | `PhysProofSoC.Cmos0.buridan_metastable_no_go` | `a42adc41ff5d` | 0 | accepted | accepted | 0.3 | 0.8 |
| `cmos0_landauer_sky130` | `PhysProofSoC.Cmos0.cmos0_landauer_slice_sky130_300k` | `c82a215ebba6` | 0 | accepted | accepted | 0.4 | 1.0 |
| `cmos0_pmp_lock_byte` | `PhysProofSoC.Cmos0.cmos0_pmp_lock_byte_immutable` | `72f81416bf77` | 0 | accepted | accepted | 0.4 | 0.9 |
| `cmos0_soc014_bundle` | `PhysProofSoC.CmosMutants0.soc014_cmos0_headline_bundle` | `4811efcf9dca` | 0 | accepted | accepted | 0.4 | 1.3 |
| `cmos0_vault_gate` | `PhysProofSoC.Cmos0.cmos0_vault_gate_blocks_non_mmode` | `baeed5a5c3d5` | 0 | accepted | accepted | 0.3 | 0.9 |
| `companion_exponential_gauge_cic0` | `PhysProof.Analysis.Matrix.CompanionExponentialGaugeCert.companion_exponential_gauge_cic0_certificate` | `e26fc60cee26` | 0 | accepted | accepted | 0.3 | 1.3 |
| `digital_bootstrap` | `PhysProof.kernel_simulable_by_bf` | `f65a49af0b82` | 3 | rejected: strings | accepted | 1.3 | 7.1 |
| `elitzur_theorem_full` | `PhysProof.elitzur_theorem_statement` | `68f6d5517465` | 3 | rejected: strings | accepted | 13.6 | 83.1 |
| `gap_detector_bitmap_pure` | `PhysProof.gapDetectorBitmap_correct` | `4eec0afd0f5a` | 3 | rejected: strings | accepted | 7.3 | 29.4 |
| `goe_2d_gaussian_density` | `PhysProof.Physics.Quantum.GOERMTUniversality.goe2DGaussianDensity_eq_prod` | `e228d3acdc09` | 3 | rejected: strings, division | accepted | 15.1 | 79.4 |
| `goe_avoided_crossing` | `PhysProof.Physics.Quantum.GOERMTUniversality.goe_avoided_crossing_lower_bound` | `17cbfef4d1d8` | 3 | rejected: strings | accepted | 5.8 | 31.4 |
| `goe_gue_vs_goe` | `PhysProof.Physics.Quantum.GOERMTUniversality.wignerGUE_div_wignerGOE_tendsto_zero` | `47a319105c84` | 3 | rejected: strings, division | accepted | 12.9 | 64.1 |
| `goe_so2_preserves_gap` | `PhysProof.Physics.Quantum.GOERMTUniversality.so2_conj_preserves_goeGap` | `e819c187e16b` | 3 | rejected: strings | accepted | 9.3 | 52.1 |
| `grid_exists_flip` | `PhysProof.GridAreaLaw.exists_flip` | `a7952ef50412` | 3 | rejected: strings | accepted | 0.5 | 4.1 |
| `hardware_mdl_erasure_cic0` | `PhysProof.InformationThermodynamics.PhysicalMDLSiliconBridge.hardware_encoder_erasure_envelope_cic0` | `4dcd41b50b8f` | 0 | accepted | accepted | 0.4 | 0.7 |
| `hensen2015_e4` | `PhysProof.Validation.RawData.MicroKernel.hensen2015_e4_certificate` | `7c880070bbee` | 0 | rejected: division | accepted | 0.7 | 1.9 |
| `integer_gram_psd_cic0` | `PhysProof.Analysis.Operator.IntegerGramPSDCert.integer_gram_psd_cic0_certificate` | `e6ecf9b5e38f` | 0 | accepted | accepted | 0.5 | 1.5 |
| `it_from_bit_gap` | `PhysProof.gapDetectorDirect_eq_hasGap` | `64f36d9c0513` | 3 | rejected: strings | accepted | 1.2 | 7.9 |
| `kerr_cauchy_scc` | `PhysProof.Physics.Gravity.KerrCauchyHorizon.kerr_cauchy_horizon_scc_blueshift_instability` | `f7b771b32b84` | 3 | rejected: strings, division | accepted | 10.7 | 74.3 |
| `landauer_raw_trajectory_e4` | `PhysProof.Validation.RawData.LandauerRawTrajectoryCert.landauer_raw_trajectory_e4_certificate` | `65025fbc8988` | 0 | rejected: division | accepted | 0.4 | 1.2 |
| `leanos_const_time` | `PhysProofISA.ConstTime.checkBlockCt_trace_sound` | `8e8510e11234` | 3 | rejected: strings, division | accepted | 3.9 | 19.6 |
| `leanos_isolation_opt` | `PhysProofOS.BootProof.isolation_superopt_traps_and_boots_ok` | `10bb7ebcf897` | 3 | rejected: strings, division | accepted | 2.4 | 13.8 |
| `leanos_microkernel_opt` | `PhysProofOS.Microkernel.microkernel_superopt_boots_ok` | `e3246c1a316a` | 3 | rejected: strings, division | accepted | 2.9 | 27.1 |
| `leanos_noninterference` | `PhysProofOS.SecurityProof.umode_secret_noninterference` | `df620cf33b79` | 3 | rejected: strings, division | accepted | 3.0 | 17.4 |
| `leanos_p61_prime` | `PhysProofISA.ItsCrypto.p61_prime` | `8fece0480ee5` | 3 | rejected: strings, division | accepted | 1.8 | 11.9 |
| `leanos_p61_rv64_mac` | `PhysProofOS.P61Rv64Mac.wcMac61Routine_universal_unique_key` | `6ad5b012f6fb` | 3 | rejected: strings, division | accepted | 6.7 | 21.9 |
| `leanos_roundtrip_ni` | `PhysProofOS.Microkernel.roundtrip_ecall_noninterference` | `517a1c3d03fa` | 3 | rejected: strings, division | accepted | 2.6 | 15.9 |
| `leanos_rustc_crypto` | `PhysProofOS.RustcCryptoValidation.rustc_crypto_bundle_valid` | `11145b9c8bd1` | 3 | rejected: strings, division | accepted | 4.7 | 20.1 |
| `leanos_rustc_validation` | `PhysProofOS.RustcValidation.rustc_stage1_contract_end_to_end` | `99d76c949641` | 3 | rejected: strings, division | accepted | 3.2 | 20.9 |
| `leanos_stage3_sv39_opt` | `PhysProofOS.Stage3Sv39Ipc.stage3_superopt_boots_ok` | `c685c259e4d4` | 3 | rejected: strings, division | accepted | 5.8 | 48.2 |
| `leanos_stage3_vault_pmp` | `PhysProofOS.Stage3Sv39Ipc.stage3_booted_pmp_blocks_adversarial_vault_pte` | `00708d7e8b5e` | 3 | rejected: strings, division | accepted | 6.3 | 47.4 |
| `leanos_superopt_certs` | `PhysProofOS.SuperoptCerts.superopt_certs_headline_bundle` | `b769841dae25` | 3 | rejected: strings, division | accepted | 3.9 | 27.0 |
| `leanos_superopt_chacha20` | `PhysProofOS.SuperoptChaChaPoly.superopt_chacha20_headline_bundle` | `2831c1ec5cdb` | 3 | rejected: strings, division | accepted | 4.5 | 23.3 |
| `leanos_superopt_crypto_certs` | `PhysProofOS.SuperoptCryptoCerts.superopt_crypto_certs_headline_bundle` | `33b1a1708c01` | 3 | rejected: strings, division | accepted | 5.4 | 24.9 |
| `leanos_superopt_equiv` | `PhysProofOS.SuperoptEquiv.superopt_ct_headline_bundle` | `f0387164a942` | 3 | rejected: strings, division | accepted | 4.7 | 26.5 |
| `leanos_superopt_poly1305` | `PhysProofOS.SuperoptChaChaPoly.superopt_poly1305_headline_bundle` | `02616b249cdd` | 3 | rejected: strings, division | accepted | 5.4 | 24.0 |
| `leanos_superopt_rom_splice` | `PhysProofOS.SuperoptRomSplice.superopt_rom_splice_headline_bundle` | `c13663e875b6` | 3 | rejected: strings, division | accepted | 6.0 | 22.4 |
| `leanos_sv39_pmp` | `PhysProofOS.SecurityProof.sv39_vault_unmapped_pmp_layered` | `488586e4e8ea` | 3 | rejected: strings, division | accepted | 2.0 | 11.6 |
| `leanos_wc_mac61` | `PhysProofISA.ItsCrypto.wcMac61_universal_unique_key` | `251fd7e74194` | 3 | rejected: strings, division | accepted | 2.1 | 15.0 |
| `leanos_wc_poly_bound` | `PhysProofISA.ItsCrypto.wcPolyMac61_forgery_keys_le` | `96301437132b` | 3 | rejected: strings, division | accepted | 2.9 | 13.9 |
| `lindblad2q_crown_e4` | `PhysProof.NeuralControl.KernelReplay.Lindblad2QCert.lindblad2q_crown_e4_certificate` | `4d846428cbe8` | 0 | rejected: division | accepted | 2.5 | 3.6 |
| `neural_duffing_1lsb_tamper` | `PhysProof.NeuralControl.DuffingCert.duffing_1lsb_tamper_rejected` | `e32842ed16d0` | 0 | rejected: division | accepted | 0.5 | 1.4 |
| `neural_duffing_leaf_spot` | `PhysProof.NeuralControl.DuffingCert.duffing_leaf_spot_check` | `ada3e3a41e0a` | 0 | rejected: division | accepted | 0.5 | 1.4 |
| `neural_duffing_passive_fail` | `PhysProof.NeuralControl.DuffingCert.duffing_passive_u0_rejected` | `84851f3f1819` | 0 | rejected: division | accepted | 0.5 | 1.2 |
| `neural_duffing_whole_tree` | `PhysProof.NeuralControl.DuffingCert.duffing_cert_tree_ok` | `42265901c933` | 0 | rejected: division | accepted | 37.1 | 30.0 |
| `neutrino_oscillation_poisson_e4` | `PhysProof.Validation.RawData.NeutrinoOscillationPoissonCert.neutrino_oscillation_poisson_e4_certificate` | `cbd1c5544de6` | 0 | rejected: division | accepted | 0.4 | 1.1 |
| `nist_17_04_e4` | `PhysProof.Validation.RawData.NistBell2015Cert.nist_17_04_completeblind_e4_certificate` | `9a1ec6038aa9` | 0 | rejected: division | accepted | 0.5 | 1.8 |
| `nist_19_45_e4` | `PhysProof.Validation.RawData.NistBell2015Cert.nist_19_45_e4_certificate` | `38aee762a566` | 0 | rejected: division | accepted | 0.4 | 1.5 |
| `nist_neg_lhv_100m` | `PhysProof.Validation.RawData.NistBell2015Cert.nist_negControl_lhv_biased_100M_certificate` | `bcbd88ced40c` | 0 | accepted | accepted | 0.5 | 1.3 |
| `pi_barrier_cyl_blowup` | `PhysProof.NumberTheory.Pi.barrierAlpha_cylinderDensity_blowup` | `3fd1f46792cf` | 3 | rejected: strings | accepted | 11.7 | 79.8 |
| `pi_bc_decay_barrier` | `PhysProof.NumberTheory.Pi.HypothesisABarrier.decay_and_irrationality_insufficient_for_hypothesisA` | `7de1c841133b` | 3 | rejected: strings | accepted | 11.9 | 80.8 |
| `pi_bc_den_odd` | `PhysProof.NumberTheory.Pi.HypothesisABarrier.baileyCrandallR_den_odd` | `928bd4c1eeb8` | 3 | rejected: strings | accepted | 6.6 | 33.2 |
| `pi_bc_orbit_partial` | `PhysProof.NumberTheory.Pi.baileyCrandallOrbit_eq_fract_partialSum` | `63fb7ef86317` | 3 | rejected: strings | accepted | 5.7 | 35.1 |
| `pi_bc_r_eq_bbp` | `PhysProof.NumberTheory.Pi.baileyCrandallR_succ_eq_bbpTerm` | `5f3ccfa41397` | 3 | rejected: strings | accepted | 7.5 | 40.9 |
| `pi_exists_incompressible` | `PhysProof.NumberTheory.Pi.exists_incompressible_string` | `d648fade99d6` | 3 | rejected: strings | accepted | 3.2 | 25.3 |
| `pi_hotspot_cyl_iff_int` | `PhysProof.NumberTheory.Pi.hasBoundedCylinderDensity_iff_hasBoundedIntervalDensity` | `73198d45dde1` | 3 | rejected: strings | accepted | 8.4 | 51.7 |
| `pi_log2_tail_bound` | `PhysProof.NumberTheory.Pi.logTwoTail_lt` | `dbd6924a8606` | 3 | rejected: strings | accepted | 8.9 | 55.1 |
| `pi_not_well_dist_pow_mul` | `PhysProof.NumberTheory.Pi.HypothesisABarrier.not_isWellDistributedModOne_pow_mul` | `1d0d7afdcc35` | 3 | rejected: strings | accepted | 8.0 | 46.9 |
| `pi_pisq_tail_bound` | `PhysProof.NumberTheory.Pi.abs_piSqTail_le` | `a57cacc1e64d` | 3 | rejected: strings | accepted | 6.2 | 54.6 |
| `pi_saha_ml_term_limit` | `PhysProof.NumberTheory.Pi.origTerm_tendsto_madhavaLeibniz` | `f1d5e5f7183e` | 3 | rejected: strings | accepted | 6.8 | 28.0 |
| `pi_stoneham_computable` | `PhysProof.NumberTheory.Pi.stoneham_two_three_binarySeq_computable` | `d7478352587a` | 3 | rejected: strings | accepted | 12.7 | 59.1 |
| `pi_stoneham_irrational` | `PhysProof.NumberTheory.Pi.irrational_stoneham` | `60788eb5904b` | 3 | rejected: strings | accepted | 7.0 | 54.9 |
| `pi_tmd_defeat` | `PhysProof.NumberTheory.Pi.tableMakersDilemma_defeat` | `0fc7ce5de46a` | 3 | rejected: strings, division | accepted | 12.6 | 74.0 |
| `pi_wall_normality` | `PhysProof.NumberTheory.Pi.isBorelNormal_iff_isEquidistributedModOne_pow` | `01154bee52c1` | 3 | rejected: strings | accepted | 9.3 | 47.0 |
| `piso_commbin_comm` | `PhysProof.Metatheory.TheoremIsoHash.pisoHash_commBin_comm` | `56cf8ad90bac` | 3 | rejected: strings, division | accepted | 1.6 | 15.4 |
| `prefix_mdl_cic0` | `PhysProof.AlgorithmicInfo.AsymptoticTwoPartMDL.prefix_mdl_cic0_certificate` | `b1021cfae07a` | 0 | accepted | accepted | 0.3 | 0.9 |
| `quadrotor6d_crown_e4` | `PhysProof.NeuralControl.KernelReplay.Quadrotor6DCert.quadrotor6d_crown_e4_certificate` | `e3c6c15b2c9b` | 0 | rejected: division | accepted | 2.0 | 3.0 |
| `random_sat_threshold` | `PhysProof.RandomSAT.fixed_clause_limiting_threshold` | `d52eb8e28ae2` | 3 | rejected: strings, division | accepted | 15.3 | 92.6 |
| `rellich_lp_extend_norm` | `PhysProof.Analysis.Sobolev.lpExtendByZero_norm_eq` | `5524386909bb` | 3 | rejected: strings, division | accepted | 19.0 | 97.6 |
| `sat_hardness_first_moment` | `PhysProof.sat_hardness_first_moment_bound_matches_derived` | `9cde5052405f` | 3 | rejected: strings | accepted | 7.0 | 36.3 |
| `savi_mdl_block_cic0` | `PhysProof.Validation.RawData.SaviMdlEProcess.savi_mdl_block_domination_cic0_certificate` | `284d1ed2fa03` | 0 | accepted | accepted | 0.3 | 1.4 |
| `scale_conformal_4d` | `PhysProof.Physics.QFT.ScaleToConformal4D.scale_to_conformal_4d_and_so42_lie_algebra` | `6f4fda8da185` | 3 | rejected: strings | accepted | 13.6 | 73.8 |
| `sdp_crown_1lsb_tamper_rejected` | `PhysProof.NeuralControl.SDPCrown.sdpCrown_1lsb_dual_tamper_rejected` | `e3023126e320` | 0 | accepted | accepted | 0.4 | 1.2 |
| `sdp_crown_4neuron_witness` | `PhysProof.NeuralControl.SDPCrown.sdpCrown_4neuron_witness_ok` | `6e4770986981` | 0 | accepted | accepted | 0.4 | 1.0 |
| `so42_full_15d_virial` | `PhysProof.Physics.QFT.ScaleToConformal4D.so42_full_15d_lie_algebra_and_polchinski_improvement` | `dbcdd61ec4d9` | 3 | rejected: strings | accepted | 13.4 | 75.3 |
| `soc_custom0_dec` | `PhysProofSoC.RtlIr.ir_custom0_zeroize_traps_non_mmode` | `77e660d64773` | 3 | rejected: strings, division | accepted | 1.4 | 10.5 |
| `soc_custom0_mac61` | `PhysProofSoC.RefinementProof.rtl_custom0_mac61_eq_wcMac61` | `3e43bff68105` | 3 | rejected: strings, division | accepted | 1.9 | 13.7 |
| `soc_custom0_zeroize_trap` | `PhysProofSoC.RefinementProof.rtl_custom0_zeroize_traps_non_mmode` | `aebe9e9508e9` | 3 | rejected: strings | accepted | 3.3 | 14.4 |
| `soc_cycle_ni` | `PhysProofSoC.RefinementProof.rtl_cycle_vault_noninterference` | `8223c3df21f0` | 3 | rejected: strings, division | accepted | 2.9 | 21.6 |
| `soc_inst_refines` | `PhysProofSoC.RefinementProof.rtl_inst_refines_stepSecure` | `6ffba438c85e` | 3 | rejected: strings, division | accepted | 4.9 | 22.1 |
| `soc_landauer_zeroize` | `PhysProofSoC.LandauerTile.bitErasures_zeroize_exact` | `eafa484951b2` | 3 | rejected: strings | accepted | 1.3 | 8.5 |
| `soc_lrat0_stage0_cic0` | `PhysProofSoC.Lrat0.lrat0_stage0_cic0_headline_bundle` | `fef2734f0914` | 0 | accepted | accepted | 0.4 | 1.3 |
| `soc_mac61_eq` | `PhysProofSoC.Mac61Tile.hwMac61_eq_wcMac61` | `355d0eac9101` | 3 | rejected: strings, division | accepted | 2.6 | 9.2 |
| `soc_pmp_lock` | `PhysProofSoC.RtlIr.ir_pmp_lock_byte_immutable` | `364c1278ec62` | 3 | rejected: strings | accepted | 1.7 | 14.0 |
| `soc_rtl_const_time` | `PhysProofSoC.RtlConstTime.rtl_ct_wasm_bundle` | `b84af8ca9892` | 3 | rejected: strings, division | accepted | 2.8 | 16.1 |
| `soc_rtl_const_time_pmp` | `PhysProofSoC.RtlConstTime.rtl_ct_stage3Pmp_wasm_bundle` | `ec4513a8e005` | 3 | rejected: strings, division | accepted | 3.8 | 16.9 |
| `soc_rtl_ir_ct_mul` | `PhysProofSoC.RtlIr.ir_ct_mul_ctrl_operand_independent` | `45bae9a1fd41` | 3 | rejected: strings | accepted | 1.4 | 11.7 |
| `soc_stage3_refines` | `PhysProofSoC.RefinementProof.rtl_inst_refines_stepStage3` | `72a9d6e83af4` | 3 | rejected: strings, division | accepted | 2.5 | 15.2 |
| `soc_sv39_vault_sep` | `PhysProofSoC.RefinementProof.rtl_sv39_separates_page_fault_from_vault_pmp_fault` | `4cfe0aaeae1d` | 3 | rejected: strings, division | accepted | 2.9 | 21.0 |
| `soc_vault_gate` | `PhysProofSoC.RtlIr.ir_vault_gate_blocks_non_mmode` | `f2b2dd9f761c` | 3 | rejected: strings | accepted | 1.4 | 10.2 |
| `stage0_lrat_rv64_cic0` | `PhysProofOS.Stage0LratValidation.stage0_lrat_rv64_validation_cic0_bundle` | `dc3c102313c7` | 0 | rejected: division | accepted | 1.0 | 2.2 |
| `storz_superconducting_bell_e4` | `PhysProof.Validation.RawData.StorzSuperconductingBellCert.storz_superconducting_bell_e4_certificate` | `183da3e99668` | 0 | accepted | accepted | 0.5 | 1.2 |
| `symplectic4d_crown_e4` | `PhysProof.NeuralControl.KernelReplay.Symplectic4DCert.symplectic4d_crown_e4_certificate` | `546faa9f736f` | 0 | rejected: division | accepted | 1.5 | 2.3 |
| `symplectic_cayley_midpoint` | `PhysProof.Symplectic.KernelClosures.cayley_midpoint_det_eq_kernel` | `61db58794a34` | 0 | accepted | accepted | 0.4 | 1.2 |
| `symplectic_ctrl_adaptive_h` | `PhysProof.Symplectic.KernelClosures.adaptive_step_breaks_symplectic_kernel` | `ed659f9d4674` | 0 | accepted | accepted | 0.3 | 0.7 |
| `symplectic_ctrl_euler_blowup` | `PhysProof.Symplectic.KernelClosures.explicitEulerHO_energy_iterate_kernel` | `16e0b1eff024` | 0 | accepted | accepted | 0.4 | 1.4 |
| `symplectic_ctrl_rk4_nonsymp` | `PhysProof.Symplectic.KernelClosures.rk4_non_symplectic_witness_kernel` | `3317c428bc0b` | 0 | accepted | accepted | 0.3 | 0.8 |
| `symplectic_discrete_noether` | `PhysProof.Symplectic.KernelClosures.discrete_noether_telescoping_kernel` | `1d5169948a34` | 0 | accepted | accepted | 0.5 | 1.2 |
| `symplectic_stormer_verlet` | `PhysProof.Symplectic.KernelClosures.stormerVerlet_symplectic_kernel` | `26936950ac17` | 0 | accepted | accepted | 0.4 | 1.4 |
| `symplectic_verlet_shadow` | `PhysProof.Symplectic.KernelClosures.verletHO_shadow_iterate_kernel` | `93c961439d89` | 0 | accepted | accepted | 0.4 | 1.4 |
| `symplectic_yoshida_3stage` | `PhysProof.Symplectic.KernelClosures.yoshida3Stage_symplectic_kernel` | `07fd1fbfc02a` | 0 | accepted | accepted | 0.4 | 1.1 |
| `system_custom0_lowering` | `PhysProofSystem.Custom0Lowering.custom0_mac61_lowers_rustc_wc_mac_block` | `f07cb2dfec6a` | 3 | rejected: strings, division | accepted | 5.4 | 22.9 |
| `theory_cert_mvw2_pilot` | `PhysProof.TheoryCerts.Mvw2Pilot.cert_bundle_all_controls_pass` | `2a004457735e` | 0 | accepted | accepted | 0.5 | 1.1 |
| `theory_cert_uv_zprime_leptoquark` | `PhysProof.TheoryCerts.UvZPrimeLeptoquark.cert_bundle_all_controls_pass` | `c422e3f09629` | 0 | accepted | accepted | 0.5 | 1.4 |
| `toffoli3q6d_crown_e4` | `PhysProof.NeuralControl.KernelReplay.Toffoli3Q6DCert.toffoli3q6d_crown_e4_certificate` | `ca4759ebf750` | 0 | rejected: division | accepted | 3.0 | 4.3 |
| `wave3_unstable_ctrl_cic0` | `PhysProof.NeuralControl.KernelReplay.Wave3UnstableCtrlCert.wave3_unstable_12d_16d_20d_crown_kernel_replay_cert` | `f6f53ed24a6b` | 0 | rejected: division | accepted | 34.0 | 32.8 |
| `zeta_bsd_benchmark_curves` | `PhysProof.NumberTheory.Zeta.HasseWeilSpectralBridge.bsd_benchmark_curves_11a1_37a1_hasse_verified` | `46d4fb822def` | 0 | accepted | accepted | 1.1 | 2.6 |
| `zeta_frobenius_cassini_positivity` | `PhysProof.NumberTheory.Zeta.HasseWeilSpectralBridge.frobenius_newton_trace_cassini_positivity` | `c18c2fc5c9c8` | 0 | accepted | accepted | 0.4 | 1.2 |
| `zeta_frobenius_gram_unitarity` | `PhysProof.NumberTheory.Zeta.HasseWeilSpectralBridge.frobenius_gram_conformal_unitarity_iff_hasse` | `bd84d4b11de8` | 0 | accepted | accepted | 0.3 | 1.3 |
| `zeta_hasse_functional_eq` | `PhysProof.NumberTheory.Zeta.HasseWeilSpectralBridge.hasse_weil_local_functional_and_positivity` | `2046265894dc` | 0 | accepted | accepted | 0.3 | 1.3 |
