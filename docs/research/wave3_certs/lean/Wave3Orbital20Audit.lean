import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Audit — Partition completeness, 100% shard coverage, Naive IBP failure, and 5/5 tamper mutants for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20TightestSafe : LeafBox := ⟨249036, 373554, (-249037 : Int), 0, 1⟩
def orbital20TightestUnsafe : LeafBox := ⟨622591, 747110, (-996147 : Int), (-747111 : Int), 2⟩
def orbital20M1WitnessLeaf : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-249037 : Int), 0, 1⟩
def orbital20M2WitnessLeaf : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-249037 : Int), 0, 1⟩
def orbital20PosQuadSafe : LeafBox := ⟨0, 249036, 498073, 747110, 1⟩
def orbital20TubeEscapeWitnessLeaf : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-249037 : Int), 0, 1⟩
def orbital20TamperBias : PlantSpec := { orbital20Spec with ctrl := { orbital20Ctrl with b2 := tamperIdx (-512 : Int) orbital20Ctrl.b2 2 } }
def orbital20TamperWeight : PlantSpec := { orbital20Spec with ctrl := { orbital20Ctrl with w2 := tamperRowCol 4 (-512 : Int) orbital20Ctrl.w2 2 } }
def orbital20DeadstickU0 : PlantSpec := { orbital20Spec with ctrl := zeroMlp orbital20Ctrl }
def orbital20ForgedUnsafeAsBall : LeafBox := { orbital20TightestUnsafe with kind := 0 }
def orbital20MutantTubeEscape : PlantSpec := { orbital20Spec with ctrl := { orbital20Ctrl with w1 := setRowCol 0 0 (setRowCol 0 0 orbital20Ctrl.w1 4) 5 } }

theorem orbital20_spec_and_schur_valid : checkPlantValid orbital20Spec = true := rfl
theorem orbital20_partition_complete : checkPartition orbital20AllLeaves = true := rfl
theorem orbital20_shards_cover_all_leaves : flattenShards [orbital20Shard0Leaves, orbital20Shard1Leaves, orbital20Shard2Leaves, orbital20Shard3Leaves, orbital20Shard4Leaves, orbital20Shard5Leaves, orbital20Shard6Leaves, orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves] = orbital20AllLeaves := rfl
theorem orbital20_leaf_count : listLen orbital20AllLeaves = 114 := rfl
theorem orbital20_naive_ibp_fails_witness : checkLeaf orbital20Spec orbital20TightestSafe true = false := rfl
theorem orbital20_m1_bias_tamper_rejected : checkLeaf orbital20TamperBias orbital20M1WitnessLeaf false = false := rfl
theorem orbital20_m2_weight_tamper_rejected : checkLeaf orbital20TamperWeight orbital20M2WitnessLeaf false = false := rfl
theorem orbital20_m3_deadstick_u0_rejected : checkLeaf orbital20DeadstickU0 orbital20PosQuadSafe false = false := rfl
theorem orbital20_m4_unsafe_breach_rejected : checkLeaf orbital20Spec orbital20ForgedUnsafeAsBall false = false := rfl
theorem orbital20_m5_tube_escape_rejected : checkLeaf orbital20MutantTubeEscape orbital20TubeEscapeWitnessLeaf false = false := rfl
theorem orbital20_m5_tube_escape_passes_clfcbf_only : checkLeafClfCbfOnly orbital20MutantTubeEscape orbital20TubeEscapeWitnessLeaf false = true := rfl

theorem orbital20_audit_cert :
    checkPlantValid orbital20Spec = true ∧
    checkPartition orbital20AllLeaves = true ∧
    flattenShards [orbital20Shard0Leaves, orbital20Shard1Leaves, orbital20Shard2Leaves, orbital20Shard3Leaves, orbital20Shard4Leaves, orbital20Shard5Leaves, orbital20Shard6Leaves, orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves] = orbital20AllLeaves ∧
    listLen orbital20AllLeaves = 114 ∧
    checkLeaf orbital20Spec orbital20TightestSafe true = false ∧
    checkLeaf orbital20TamperBias orbital20M1WitnessLeaf false = false ∧
    checkLeaf orbital20TamperWeight orbital20M2WitnessLeaf false = false ∧
    checkLeaf orbital20DeadstickU0 orbital20PosQuadSafe false = false ∧
    checkLeaf orbital20Spec orbital20ForgedUnsafeAsBall false = false ∧
    checkLeaf orbital20MutantTubeEscape orbital20TubeEscapeWitnessLeaf false = false ∧
    checkLeafClfCbfOnly orbital20MutantTubeEscape orbital20TubeEscapeWitnessLeaf false = true :=
  ⟨orbital20_spec_and_schur_valid, orbital20_partition_complete, orbital20_shards_cover_all_leaves, orbital20_leaf_count, orbital20_naive_ibp_fails_witness, orbital20_m1_bias_tamper_rejected, orbital20_m2_weight_tamper_rejected, orbital20_m3_deadstick_u0_rejected, orbital20_m4_unsafe_breach_rejected, orbital20_m5_tube_escape_rejected, orbital20_m5_tube_escape_passes_clfcbf_only⟩

end Wave3KernelReplay
