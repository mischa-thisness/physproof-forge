import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Audit — Partition completeness, 100% shard coverage, Naive IBP failure, and 5/5 tamper mutants for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16TightestSafe : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-249037 : Int), 0, 1⟩
def maglev16TightestUnsafe : LeafBox := ⟨622591, 747110, (-996147 : Int), (-747111 : Int), 2⟩
def maglev16M1WitnessLeaf : LeafBox := ⟨498073, 747110, (-747111 : Int), (-498074 : Int), 1⟩
def maglev16M2WitnessLeaf : LeafBox := ⟨498073, 747110, (-747111 : Int), (-498074 : Int), 1⟩
def maglev16PosQuadSafe : LeafBox := ⟨0, 249036, 498073, 747110, 1⟩
def maglev16TubeEscapeWitnessLeaf : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-249037 : Int), 0, 1⟩
def maglev16TamperBias : PlantSpec := { maglev16Spec with ctrl := { maglev16Ctrl with b2 := tamperIdx 1024 maglev16Ctrl.b2 1 } }
def maglev16TamperWeight : PlantSpec := { maglev16Spec with ctrl := { maglev16Ctrl with w2 := tamperRowCol 2 (-512 : Int) maglev16Ctrl.w2 1 } }
def maglev16DeadstickU0 : PlantSpec := { maglev16Spec with ctrl := zeroMlp maglev16Ctrl }
def maglev16ForgedUnsafeAsBall : LeafBox := { maglev16TightestUnsafe with kind := 0 }
def maglev16MutantTubeEscape : PlantSpec := { maglev16Spec with ctrl := { maglev16Ctrl with w1 := setRowCol 0 0 (setRowCol 0 0 maglev16Ctrl.w1 2) 3 } }

theorem maglev16_spec_and_schur_valid : checkPlantValid maglev16Spec = true := rfl
theorem maglev16_partition_complete : checkPartition maglev16AllLeaves = true := rfl
theorem maglev16_shards_cover_all_leaves : flattenShards [maglev16Shard0Leaves, maglev16Shard1Leaves, maglev16Shard2Leaves, maglev16Shard3Leaves, maglev16Shard4Leaves, maglev16Shard5Leaves, maglev16Shard6Leaves, maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves] = maglev16AllLeaves := rfl
theorem maglev16_leaf_count : listLen maglev16AllLeaves = 114 := rfl
theorem maglev16_naive_ibp_fails_witness : checkLeaf maglev16Spec maglev16TightestSafe true = false := rfl
theorem maglev16_m1_bias_tamper_rejected : checkLeaf maglev16TamperBias maglev16M1WitnessLeaf false = false := rfl
theorem maglev16_m2_weight_tamper_rejected : checkLeaf maglev16TamperWeight maglev16M2WitnessLeaf false = false := rfl
theorem maglev16_m3_deadstick_u0_rejected : checkLeaf maglev16DeadstickU0 maglev16PosQuadSafe false = false := rfl
theorem maglev16_m4_unsafe_breach_rejected : checkLeaf maglev16Spec maglev16ForgedUnsafeAsBall false = false := rfl
theorem maglev16_m5_tube_escape_rejected : checkLeaf maglev16MutantTubeEscape maglev16TubeEscapeWitnessLeaf false = false := rfl
theorem maglev16_m5_tube_escape_passes_clfcbf_only : checkLeafClfCbfOnly maglev16MutantTubeEscape maglev16TubeEscapeWitnessLeaf false = true := rfl

theorem maglev16_audit_cert :
    checkPlantValid maglev16Spec = true ∧
    checkPartition maglev16AllLeaves = true ∧
    flattenShards [maglev16Shard0Leaves, maglev16Shard1Leaves, maglev16Shard2Leaves, maglev16Shard3Leaves, maglev16Shard4Leaves, maglev16Shard5Leaves, maglev16Shard6Leaves, maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves] = maglev16AllLeaves ∧
    listLen maglev16AllLeaves = 114 ∧
    checkLeaf maglev16Spec maglev16TightestSafe true = false ∧
    checkLeaf maglev16TamperBias maglev16M1WitnessLeaf false = false ∧
    checkLeaf maglev16TamperWeight maglev16M2WitnessLeaf false = false ∧
    checkLeaf maglev16DeadstickU0 maglev16PosQuadSafe false = false ∧
    checkLeaf maglev16Spec maglev16ForgedUnsafeAsBall false = false ∧
    checkLeaf maglev16MutantTubeEscape maglev16TubeEscapeWitnessLeaf false = false ∧
    checkLeafClfCbfOnly maglev16MutantTubeEscape maglev16TubeEscapeWitnessLeaf false = true :=
  ⟨maglev16_spec_and_schur_valid, maglev16_partition_complete, maglev16_shards_cover_all_leaves, maglev16_leaf_count, maglev16_naive_ibp_fails_witness, maglev16_m1_bias_tamper_rejected, maglev16_m2_weight_tamper_rejected, maglev16_m3_deadstick_u0_rejected, maglev16_m4_unsafe_breach_rejected, maglev16_m5_tube_escape_rejected, maglev16_m5_tube_escape_passes_clfcbf_only⟩

end Wave3KernelReplay
