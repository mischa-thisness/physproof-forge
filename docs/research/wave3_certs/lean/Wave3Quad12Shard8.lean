import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 8 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S8L0 : LeafBox := ⟨124518, 186777, 0, 124518, 0⟩
theorem quad12_s8_l0_ok : checkLeaf quad12Spec quad12S8L0 false = true := rfl
def quad12S8L1 : LeafBox := ⟨186777, 249036, 0, 124518, 1⟩
theorem quad12_s8_l1_ok : checkLeaf quad12Spec quad12S8L1 false = true := rfl
def quad12S8L2 : LeafBox := ⟨249036, 373554, (-622593 : Int), (-560334 : Int), 1⟩
theorem quad12_s8_l2_ok : checkLeaf quad12Spec quad12S8L2 false = true := rfl
def quad12S8L3 : LeafBox := ⟨249036, 373554, (-560334 : Int), (-498074 : Int), 1⟩
theorem quad12_s8_l3_ok : checkLeaf quad12Spec quad12S8L3 false = true := rfl
def quad12S8L4 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), (-62260 : Int), 0, 1⟩
theorem quad12_s8_l4_ok : checkLeaf quad12Spec quad12S8L4 false = true := rfl
def quad12S8L5 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), (-62260 : Int), 0, 0⟩
theorem quad12_s8_l5_ok : checkLeaf quad12Spec quad12S8L5 false = true := rfl
def quad12S8L6 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), 373554, 435813, 1⟩
theorem quad12_s8_l6_ok : checkLeaf quad12Spec quad12S8L6 false = true := rfl
def quad12S8L7 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), 373554, 435813, 0⟩
theorem quad12_s8_l7_ok : checkLeaf quad12Spec quad12S8L7 false = true := rfl
def quad12S8L8 : LeafBox := ⟨186777, 249036, (-498074 : Int), (-435815 : Int), 1⟩
theorem quad12_s8_l8_ok : checkLeaf quad12Spec quad12S8L8 false = true := rfl
def quad12S8L9 : LeafBox := ⟨186777, 249036, (-435815 : Int), (-373556 : Int), 1⟩
theorem quad12_s8_l9_ok : checkLeaf quad12Spec quad12S8L9 false = true := rfl
def quad12S8L10 : LeafBox := ⟨124518, 186777, (-124519 : Int), (-62260 : Int), 0⟩
theorem quad12_s8_l10_ok : checkLeaf quad12Spec quad12S8L10 false = true := rfl
def quad12S8L11 : LeafBox := ⟨186777, 249036, (-124519 : Int), (-62260 : Int), 1⟩
theorem quad12_s8_l11_ok : checkLeaf quad12Spec quad12S8L11 false = true := rfl

theorem quad12_shard_8_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard8Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L0 (quad12S8L1 :: (quad12S8L2 :: (quad12S8L3 :: (quad12S8L4 :: (quad12S8L5 :: (quad12S8L6 :: (quad12S8L7 :: (quad12S8L8 :: (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([])))))))))))) quad12_s8_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L1 (quad12S8L2 :: (quad12S8L3 :: (quad12S8L4 :: (quad12S8L5 :: (quad12S8L6 :: (quad12S8L7 :: (quad12S8L8 :: (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([]))))))))))) quad12_s8_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L2 (quad12S8L3 :: (quad12S8L4 :: (quad12S8L5 :: (quad12S8L6 :: (quad12S8L7 :: (quad12S8L8 :: (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([])))))))))) quad12_s8_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L3 (quad12S8L4 :: (quad12S8L5 :: (quad12S8L6 :: (quad12S8L7 :: (quad12S8L8 :: (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([]))))))))) quad12_s8_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L4 (quad12S8L5 :: (quad12S8L6 :: (quad12S8L7 :: (quad12S8L8 :: (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([])))))))) quad12_s8_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L5 (quad12S8L6 :: (quad12S8L7 :: (quad12S8L8 :: (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([]))))))) quad12_s8_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L6 (quad12S8L7 :: (quad12S8L8 :: (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([])))))) quad12_s8_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L7 (quad12S8L8 :: (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([]))))) quad12_s8_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L8 (quad12S8L9 :: (quad12S8L10 :: (quad12S8L11 :: ([])))) quad12_s8_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L9 (quad12S8L10 :: (quad12S8L11 :: ([]))) quad12_s8_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L10 (quad12S8L11 :: ([])) quad12_s8_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S8L11 ([]) quad12_s8_l11_ok rfl))))))))))))

end Wave3KernelReplay
