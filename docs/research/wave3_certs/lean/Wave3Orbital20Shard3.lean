import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 3 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S3L0 : LeafBox := ⟨0, 249036, 498073, 747110, 1⟩
theorem orbital20_s3_l0_ok : checkLeaf orbital20Spec orbital20S3L0 false = true := rfl
def orbital20S3L1 : LeafBox := ⟨0, 249036, 747110, 996147, 1⟩
theorem orbital20_s3_l1_ok : checkLeaf orbital20Spec orbital20S3L1 false = true := rfl
def orbital20S3L2 : LeafBox := ⟨249036, 498073, 249036, 498073, 1⟩
theorem orbital20_s3_l2_ok : checkLeaf orbital20Spec orbital20S3L2 false = true := rfl
def orbital20S3L3 : LeafBox := ⟨249036, 498073, 498073, 747110, 1⟩
theorem orbital20_s3_l3_ok : checkLeaf orbital20Spec orbital20S3L3 false = true := rfl
def orbital20S3L4 : LeafBox := ⟨249036, 498073, 747110, 996147, 2⟩
theorem orbital20_s3_l4_ok : checkLeaf orbital20Spec orbital20S3L4 false = true := rfl
def orbital20S3L5 : LeafBox := ⟨498073, 747110, (-747111 : Int), (-498074 : Int), 1⟩
theorem orbital20_s3_l5_ok : checkLeaf orbital20Spec orbital20S3L5 false = true := rfl
def orbital20S3L6 : LeafBox := ⟨498073, 747110, (-498074 : Int), (-249037 : Int), 1⟩
theorem orbital20_s3_l6_ok : checkLeaf orbital20Spec orbital20S3L6 false = true := rfl
def orbital20S3L7 : LeafBox := ⟨498073, 747110, (-249037 : Int), 0, 1⟩
theorem orbital20_s3_l7_ok : checkLeaf orbital20Spec orbital20S3L7 false = true := rfl

theorem orbital20_shard_3_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard3Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S3L0 (orbital20S3L1 :: (orbital20S3L2 :: (orbital20S3L3 :: (orbital20S3L4 :: (orbital20S3L5 :: (orbital20S3L6 :: (orbital20S3L7 :: ([])))))))) orbital20_s3_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S3L1 (orbital20S3L2 :: (orbital20S3L3 :: (orbital20S3L4 :: (orbital20S3L5 :: (orbital20S3L6 :: (orbital20S3L7 :: ([]))))))) orbital20_s3_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S3L2 (orbital20S3L3 :: (orbital20S3L4 :: (orbital20S3L5 :: (orbital20S3L6 :: (orbital20S3L7 :: ([])))))) orbital20_s3_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S3L3 (orbital20S3L4 :: (orbital20S3L5 :: (orbital20S3L6 :: (orbital20S3L7 :: ([]))))) orbital20_s3_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S3L4 (orbital20S3L5 :: (orbital20S3L6 :: (orbital20S3L7 :: ([])))) orbital20_s3_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S3L5 (orbital20S3L6 :: (orbital20S3L7 :: ([]))) orbital20_s3_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S3L6 (orbital20S3L7 :: ([])) orbital20_s3_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S3L7 ([]) orbital20_s3_l7_ok rfl))))))))

end Wave3KernelReplay
