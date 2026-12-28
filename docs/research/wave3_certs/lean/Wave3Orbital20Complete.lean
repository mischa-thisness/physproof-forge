import Wave3Orbital20Audit
import Wave3Orbital20Shard0
import Wave3Orbital20Shard1
import Wave3Orbital20Shard2
import Wave3Orbital20Shard3
import Wave3Orbital20Shard4
import Wave3Orbital20Shard5
import Wave3Orbital20Shard6
import Wave3Orbital20Shard7
import Wave3Orbital20Shard8
import Wave3Orbital20Shard9
import Wave3Orbital20Shard10
import Wave3Orbital20Shard11
import Wave3Orbital20Shard12
import Wave3Orbital20Shard13
import Wave3Orbital20Shard14

/-! Wave 3 Orbital20 Complete — Symbolic pure CIC_0 composition: the checker accepts all 114 partition leaves for 20D L1/L2 Halo-Orbit. That the checker is right is not proved. -/

namespace Wave3KernelReplay

theorem orbital20_all_leaves_forward_invariant :
    listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20AllLeaves = true :=
  Eq.subst (motive := fun l => listAll (fun lf => checkLeaf orbital20Spec lf false) l = true)
    orbital20_shards_cover_all_leaves
    (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard0Leaves (flattenShards [orbital20Shard1Leaves, orbital20Shard2Leaves, orbital20Shard3Leaves, orbital20Shard4Leaves, orbital20Shard5Leaves, orbital20Shard6Leaves, orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_0_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard1Leaves (flattenShards [orbital20Shard2Leaves, orbital20Shard3Leaves, orbital20Shard4Leaves, orbital20Shard5Leaves, orbital20Shard6Leaves, orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_1_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard2Leaves (flattenShards [orbital20Shard3Leaves, orbital20Shard4Leaves, orbital20Shard5Leaves, orbital20Shard6Leaves, orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_2_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard3Leaves (flattenShards [orbital20Shard4Leaves, orbital20Shard5Leaves, orbital20Shard6Leaves, orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_3_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard4Leaves (flattenShards [orbital20Shard5Leaves, orbital20Shard6Leaves, orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_4_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard5Leaves (flattenShards [orbital20Shard6Leaves, orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_5_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard6Leaves (flattenShards [orbital20Shard7Leaves, orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_6_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard7Leaves (flattenShards [orbital20Shard8Leaves, orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_7_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard8Leaves (flattenShards [orbital20Shard9Leaves, orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_8_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard9Leaves (flattenShards [orbital20Shard10Leaves, orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_9_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard10Leaves (flattenShards [orbital20Shard11Leaves, orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_10_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard11Leaves (flattenShards [orbital20Shard12Leaves, orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_11_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard12Leaves (flattenShards [orbital20Shard13Leaves, orbital20Shard14Leaves]) orbital20_shard_12_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard13Leaves (flattenShards [orbital20Shard14Leaves]) orbital20_shard_13_forward_invariant_ok (listAll_append (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard14Leaves (flattenShards []) orbital20_shard_14_forward_invariant_ok rfl)))))))))))))))

theorem orbital20_full_partition_forward_invariant_cert :
    checkPlantValid orbital20Spec = true ∧
    checkPartition orbital20AllLeaves = true ∧
    listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20AllLeaves = true :=
  ⟨orbital20_spec_and_schur_valid, orbital20_partition_complete, orbital20_all_leaves_forward_invariant⟩

end Wave3KernelReplay
