import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 3 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S3L0 : LeafBox := ⟨498073, 747110, 747110, 996147, 2⟩
theorem quad12_s3_l0_ok : checkLeaf quad12Spec quad12S3L0 false = true := rfl
def quad12S3L1 : LeafBox := ⟨747110, 996147, (-996147 : Int), (-747111 : Int), 2⟩
theorem quad12_s3_l1_ok : checkLeaf quad12Spec quad12S3L1 false = true := rfl
def quad12S3L2 : LeafBox := ⟨747110, 996147, (-747111 : Int), (-498074 : Int), 2⟩
theorem quad12_s3_l2_ok : checkLeaf quad12Spec quad12S3L2 false = true := rfl
def quad12S3L3 : LeafBox := ⟨747110, 996147, (-498074 : Int), (-249037 : Int), 2⟩
theorem quad12_s3_l3_ok : checkLeaf quad12Spec quad12S3L3 false = true := rfl
def quad12S3L4 : LeafBox := ⟨747110, 996147, (-249037 : Int), 0, 2⟩
theorem quad12_s3_l4_ok : checkLeaf quad12Spec quad12S3L4 false = true := rfl
def quad12S3L5 : LeafBox := ⟨747110, 996147, 0, 249036, 2⟩
theorem quad12_s3_l5_ok : checkLeaf quad12Spec quad12S3L5 false = true := rfl
def quad12S3L6 : LeafBox := ⟨747110, 996147, 249036, 498073, 2⟩
theorem quad12_s3_l6_ok : checkLeaf quad12Spec quad12S3L6 false = true := rfl
def quad12S3L7 : LeafBox := ⟨747110, 996147, 498073, 747110, 2⟩
theorem quad12_s3_l7_ok : checkLeaf quad12Spec quad12S3L7 false = true := rfl
def quad12S3L8 : LeafBox := ⟨747110, 996147, 747110, 996147, 2⟩
theorem quad12_s3_l8_ok : checkLeaf quad12Spec quad12S3L8 false = true := rfl
def quad12S3L9 : LeafBox := ⟨(-747111 : Int), (-622593 : Int), 747110, 996147, 2⟩
theorem quad12_s3_l9_ok : checkLeaf quad12Spec quad12S3L9 false = true := rfl
def quad12S3L10 : LeafBox := ⟨(-622593 : Int), (-498074 : Int), 747110, 996147, 1⟩
theorem quad12_s3_l10_ok : checkLeaf quad12Spec quad12S3L10 false = true := rfl
def quad12S3L11 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 0, 249036, 1⟩
theorem quad12_s3_l11_ok : checkLeaf quad12Spec quad12S3L11 false = true := rfl

theorem quad12_shard_3_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard3Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L0 (quad12S3L1 :: (quad12S3L2 :: (quad12S3L3 :: (quad12S3L4 :: (quad12S3L5 :: (quad12S3L6 :: (quad12S3L7 :: (quad12S3L8 :: (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([])))))))))))) quad12_s3_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L1 (quad12S3L2 :: (quad12S3L3 :: (quad12S3L4 :: (quad12S3L5 :: (quad12S3L6 :: (quad12S3L7 :: (quad12S3L8 :: (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([]))))))))))) quad12_s3_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L2 (quad12S3L3 :: (quad12S3L4 :: (quad12S3L5 :: (quad12S3L6 :: (quad12S3L7 :: (quad12S3L8 :: (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([])))))))))) quad12_s3_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L3 (quad12S3L4 :: (quad12S3L5 :: (quad12S3L6 :: (quad12S3L7 :: (quad12S3L8 :: (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([]))))))))) quad12_s3_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L4 (quad12S3L5 :: (quad12S3L6 :: (quad12S3L7 :: (quad12S3L8 :: (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([])))))))) quad12_s3_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L5 (quad12S3L6 :: (quad12S3L7 :: (quad12S3L8 :: (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([]))))))) quad12_s3_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L6 (quad12S3L7 :: (quad12S3L8 :: (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([])))))) quad12_s3_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L7 (quad12S3L8 :: (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([]))))) quad12_s3_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L8 (quad12S3L9 :: (quad12S3L10 :: (quad12S3L11 :: ([])))) quad12_s3_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L9 (quad12S3L10 :: (quad12S3L11 :: ([]))) quad12_s3_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L10 (quad12S3L11 :: ([])) quad12_s3_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S3L11 ([]) quad12_s3_l11_ok rfl))))))))))))

end Wave3KernelReplay
