import Wave3Quad12Spec

/-! Wave 3 Quad12 Audit — Partition completeness, 100% shard coverage, Naive IBP failure, and 5/5 tamper mutants for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12TightestSafe : LeafBox := ⟨(-498074 : Int), (-249037 : Int), 249036, 498073, 1⟩
def quad12TightestUnsafe : LeafBox := ⟨622591, 747110, (-996147 : Int), (-747111 : Int), 2⟩
def quad12M1WitnessLeaf : LeafBox := ⟨498073, 747110, (-747111 : Int), (-498074 : Int), 1⟩
def quad12M2WitnessLeaf : LeafBox := ⟨498073, 747110, (-747111 : Int), (-498074 : Int), 1⟩
def quad12PosQuadSafe : LeafBox := ⟨0, 249036, 498073, 747110, 1⟩
def quad12TubeEscapeWitnessLeaf : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-249037 : Int), 0, 1⟩
def quad12TamperBias : PlantSpec := { quad12Spec with ctrl := { quad12Ctrl with b2 := tamperIdx 1024 quad12Ctrl.b2 1 } }
def quad12TamperWeight : PlantSpec := { quad12Spec with ctrl := { quad12Ctrl with w1 := tamperRowCol 0 (-1024 : Int) quad12Ctrl.w1 2 } }
def quad12DeadstickU0 : PlantSpec := { quad12Spec with ctrl := zeroMlp quad12Ctrl }
def quad12ForgedUnsafeAsBall : LeafBox := { quad12TightestUnsafe with kind := 0 }
def quad12MutantTubeEscape : PlantSpec := { quad12Spec with ctrl := { quad12Ctrl with w1 := setRowCol 0 0 (setRowCol 0 0 quad12Ctrl.w1 2) 3 } }

theorem quad12_spec_and_schur_valid : checkPlantValid quad12Spec = true := rfl
theorem quad12_partition_complete : checkPartition quad12AllLeaves = true := rfl
theorem quad12_shards_cover_all_leaves : flattenShards [quad12Shard0Leaves, quad12Shard1Leaves, quad12Shard2Leaves, quad12Shard3Leaves, quad12Shard4Leaves, quad12Shard5Leaves, quad12Shard6Leaves, quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves] = quad12AllLeaves := rfl
theorem quad12_leaf_count : listLen quad12AllLeaves = 110 := rfl
theorem quad12_naive_ibp_fails_witness : checkLeaf quad12Spec quad12TightestSafe true = false := rfl
theorem quad12_m1_bias_tamper_rejected : checkLeaf quad12TamperBias quad12M1WitnessLeaf false = false := rfl
theorem quad12_m2_weight_tamper_rejected : checkLeaf quad12TamperWeight quad12M2WitnessLeaf false = false := rfl
theorem quad12_m3_deadstick_u0_rejected : checkLeaf quad12DeadstickU0 quad12PosQuadSafe false = false := rfl
theorem quad12_m4_unsafe_breach_rejected : checkLeaf quad12Spec quad12ForgedUnsafeAsBall false = false := rfl
theorem quad12_m5_tube_escape_rejected : checkLeaf quad12MutantTubeEscape quad12TubeEscapeWitnessLeaf false = false := rfl
theorem quad12_m5_tube_escape_passes_clfcbf_only : checkLeafClfCbfOnly quad12MutantTubeEscape quad12TubeEscapeWitnessLeaf false = true := rfl

theorem quad12_audit_cert :
    checkPlantValid quad12Spec = true ∧
    checkPartition quad12AllLeaves = true ∧
    flattenShards [quad12Shard0Leaves, quad12Shard1Leaves, quad12Shard2Leaves, quad12Shard3Leaves, quad12Shard4Leaves, quad12Shard5Leaves, quad12Shard6Leaves, quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves] = quad12AllLeaves ∧
    listLen quad12AllLeaves = 110 ∧
    checkLeaf quad12Spec quad12TightestSafe true = false ∧
    checkLeaf quad12TamperBias quad12M1WitnessLeaf false = false ∧
    checkLeaf quad12TamperWeight quad12M2WitnessLeaf false = false ∧
    checkLeaf quad12DeadstickU0 quad12PosQuadSafe false = false ∧
    checkLeaf quad12Spec quad12ForgedUnsafeAsBall false = false ∧
    checkLeaf quad12MutantTubeEscape quad12TubeEscapeWitnessLeaf false = false ∧
    checkLeafClfCbfOnly quad12MutantTubeEscape quad12TubeEscapeWitnessLeaf false = true :=
  ⟨quad12_spec_and_schur_valid, quad12_partition_complete, quad12_shards_cover_all_leaves, quad12_leaf_count, quad12_naive_ibp_fails_witness, quad12_m1_bias_tamper_rejected, quad12_m2_weight_tamper_rejected, quad12_m3_deadstick_u0_rejected, quad12_m4_unsafe_breach_rejected, quad12_m5_tube_escape_rejected, quad12_m5_tube_escape_passes_clfcbf_only⟩

end Wave3KernelReplay
