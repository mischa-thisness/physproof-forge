import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 3 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S3L0 : LeafBox := ⟨0, 249036, (-747111 : Int), (-498074 : Int), 1⟩
theorem maglev16_s3_l0_ok : checkLeaf maglev16Spec maglev16S3L0 false = true := rfl
def maglev16S3L1 : LeafBox := ⟨0, 249036, 498073, 747110, 1⟩
theorem maglev16_s3_l1_ok : checkLeaf maglev16Spec maglev16S3L1 false = true := rfl
def maglev16S3L2 : LeafBox := ⟨0, 249036, 747110, 996147, 1⟩
theorem maglev16_s3_l2_ok : checkLeaf maglev16Spec maglev16S3L2 false = true := rfl
def maglev16S3L3 : LeafBox := ⟨249036, 498073, 0, 249036, 1⟩
theorem maglev16_s3_l3_ok : checkLeaf maglev16Spec maglev16S3L3 false = true := rfl
def maglev16S3L4 : LeafBox := ⟨249036, 498073, 249036, 498073, 1⟩
theorem maglev16_s3_l4_ok : checkLeaf maglev16Spec maglev16S3L4 false = true := rfl
def maglev16S3L5 : LeafBox := ⟨249036, 498073, 498073, 747110, 1⟩
theorem maglev16_s3_l5_ok : checkLeaf maglev16Spec maglev16S3L5 false = true := rfl
def maglev16S3L6 : LeafBox := ⟨249036, 498073, 747110, 996147, 2⟩
theorem maglev16_s3_l6_ok : checkLeaf maglev16Spec maglev16S3L6 false = true := rfl
def maglev16S3L7 : LeafBox := ⟨498073, 747110, (-747111 : Int), (-498074 : Int), 1⟩
theorem maglev16_s3_l7_ok : checkLeaf maglev16Spec maglev16S3L7 false = true := rfl

theorem maglev16_shard_3_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard3Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S3L0 (maglev16S3L1 :: (maglev16S3L2 :: (maglev16S3L3 :: (maglev16S3L4 :: (maglev16S3L5 :: (maglev16S3L6 :: (maglev16S3L7 :: ([])))))))) maglev16_s3_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S3L1 (maglev16S3L2 :: (maglev16S3L3 :: (maglev16S3L4 :: (maglev16S3L5 :: (maglev16S3L6 :: (maglev16S3L7 :: ([]))))))) maglev16_s3_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S3L2 (maglev16S3L3 :: (maglev16S3L4 :: (maglev16S3L5 :: (maglev16S3L6 :: (maglev16S3L7 :: ([])))))) maglev16_s3_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S3L3 (maglev16S3L4 :: (maglev16S3L5 :: (maglev16S3L6 :: (maglev16S3L7 :: ([]))))) maglev16_s3_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S3L4 (maglev16S3L5 :: (maglev16S3L6 :: (maglev16S3L7 :: ([])))) maglev16_s3_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S3L5 (maglev16S3L6 :: (maglev16S3L7 :: ([]))) maglev16_s3_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S3L6 (maglev16S3L7 :: ([])) maglev16_s3_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S3L7 ([]) maglev16_s3_l7_ok rfl))))))))

end Wave3KernelReplay
