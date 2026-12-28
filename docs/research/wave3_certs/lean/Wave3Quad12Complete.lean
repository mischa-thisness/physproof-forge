import Wave3Quad12Audit
import Wave3Quad12Shard0
import Wave3Quad12Shard1
import Wave3Quad12Shard2
import Wave3Quad12Shard3
import Wave3Quad12Shard4
import Wave3Quad12Shard5
import Wave3Quad12Shard6
import Wave3Quad12Shard7
import Wave3Quad12Shard8
import Wave3Quad12Shard9

/-! Wave 3 Quad12 Complete — Symbolic pure CIC_0 composition: the checker accepts all 110 partition leaves for 12D Inverted-Hover Quadrotor. That the checker is right is not proved. -/

namespace Wave3KernelReplay

theorem quad12_all_leaves_forward_invariant :
    listAll (fun lf => checkLeaf quad12Spec lf false) quad12AllLeaves = true :=
  Eq.subst (motive := fun l => listAll (fun lf => checkLeaf quad12Spec lf false) l = true)
    quad12_shards_cover_all_leaves
    (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard0Leaves (flattenShards [quad12Shard1Leaves, quad12Shard2Leaves, quad12Shard3Leaves, quad12Shard4Leaves, quad12Shard5Leaves, quad12Shard6Leaves, quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves]) quad12_shard_0_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard1Leaves (flattenShards [quad12Shard2Leaves, quad12Shard3Leaves, quad12Shard4Leaves, quad12Shard5Leaves, quad12Shard6Leaves, quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves]) quad12_shard_1_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard2Leaves (flattenShards [quad12Shard3Leaves, quad12Shard4Leaves, quad12Shard5Leaves, quad12Shard6Leaves, quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves]) quad12_shard_2_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard3Leaves (flattenShards [quad12Shard4Leaves, quad12Shard5Leaves, quad12Shard6Leaves, quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves]) quad12_shard_3_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard4Leaves (flattenShards [quad12Shard5Leaves, quad12Shard6Leaves, quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves]) quad12_shard_4_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard5Leaves (flattenShards [quad12Shard6Leaves, quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves]) quad12_shard_5_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard6Leaves (flattenShards [quad12Shard7Leaves, quad12Shard8Leaves, quad12Shard9Leaves]) quad12_shard_6_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard7Leaves (flattenShards [quad12Shard8Leaves, quad12Shard9Leaves]) quad12_shard_7_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard8Leaves (flattenShards [quad12Shard9Leaves]) quad12_shard_8_forward_invariant_ok (listAll_append (fun lf => checkLeaf quad12Spec lf false) quad12Shard9Leaves (flattenShards []) quad12_shard_9_forward_invariant_ok rfl))))))))))

theorem quad12_full_partition_forward_invariant_cert :
    checkPlantValid quad12Spec = true ∧
    checkPartition quad12AllLeaves = true ∧
    listAll (fun lf => checkLeaf quad12Spec lf false) quad12AllLeaves = true :=
  ⟨quad12_spec_and_schur_valid, quad12_partition_complete, quad12_all_leaves_forward_invariant⟩

end Wave3KernelReplay
