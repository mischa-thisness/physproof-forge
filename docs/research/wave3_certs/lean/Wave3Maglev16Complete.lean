import Wave3Maglev16Audit
import Wave3Maglev16Shard0
import Wave3Maglev16Shard1
import Wave3Maglev16Shard2
import Wave3Maglev16Shard3
import Wave3Maglev16Shard4
import Wave3Maglev16Shard5
import Wave3Maglev16Shard6
import Wave3Maglev16Shard7
import Wave3Maglev16Shard8
import Wave3Maglev16Shard9
import Wave3Maglev16Shard10
import Wave3Maglev16Shard11
import Wave3Maglev16Shard12
import Wave3Maglev16Shard13
import Wave3Maglev16Shard14

/-! Wave 3 Maglev16 Complete — Symbolic pure CIC_0 composition: the checker accepts all 114 partition leaves for 16D Earnshaw-Repulsive MagLev. That the checker is right is not proved. -/

namespace Wave3KernelReplay

theorem maglev16_all_leaves_forward_invariant :
    listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16AllLeaves = true :=
  Eq.subst (motive := fun l => listAll (fun lf => checkLeaf maglev16Spec lf false) l = true)
    maglev16_shards_cover_all_leaves
    (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard0Leaves (flattenShards [maglev16Shard1Leaves, maglev16Shard2Leaves, maglev16Shard3Leaves, maglev16Shard4Leaves, maglev16Shard5Leaves, maglev16Shard6Leaves, maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_0_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard1Leaves (flattenShards [maglev16Shard2Leaves, maglev16Shard3Leaves, maglev16Shard4Leaves, maglev16Shard5Leaves, maglev16Shard6Leaves, maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_1_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard2Leaves (flattenShards [maglev16Shard3Leaves, maglev16Shard4Leaves, maglev16Shard5Leaves, maglev16Shard6Leaves, maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_2_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard3Leaves (flattenShards [maglev16Shard4Leaves, maglev16Shard5Leaves, maglev16Shard6Leaves, maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_3_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard4Leaves (flattenShards [maglev16Shard5Leaves, maglev16Shard6Leaves, maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_4_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard5Leaves (flattenShards [maglev16Shard6Leaves, maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_5_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard6Leaves (flattenShards [maglev16Shard7Leaves, maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_6_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard7Leaves (flattenShards [maglev16Shard8Leaves, maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_7_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard8Leaves (flattenShards [maglev16Shard9Leaves, maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_8_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard9Leaves (flattenShards [maglev16Shard10Leaves, maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_9_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard10Leaves (flattenShards [maglev16Shard11Leaves, maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_10_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard11Leaves (flattenShards [maglev16Shard12Leaves, maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_11_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard12Leaves (flattenShards [maglev16Shard13Leaves, maglev16Shard14Leaves]) maglev16_shard_12_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard13Leaves (flattenShards [maglev16Shard14Leaves]) maglev16_shard_13_forward_invariant_ok (listAll_append (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard14Leaves (flattenShards []) maglev16_shard_14_forward_invariant_ok rfl)))))))))))))))

theorem maglev16_full_partition_forward_invariant_cert :
    checkPlantValid maglev16Spec = true ∧
    checkPartition maglev16AllLeaves = true ∧
    listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16AllLeaves = true :=
  ⟨maglev16_spec_and_schur_valid, maglev16_partition_complete, maglev16_all_leaves_forward_invariant⟩

end Wave3KernelReplay
