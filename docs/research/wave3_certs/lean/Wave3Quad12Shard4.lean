import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 4 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S4L0 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 0, 249036, 1⟩
theorem quad12_s4_l0_ok : checkLeaf quad12Spec quad12S4L0 false = true := rfl
def quad12S4L1 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 498073, 747110, 1⟩
theorem quad12_s4_l1_ok : checkLeaf quad12Spec quad12S4L1 false = true := rfl
def quad12S4L2 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 747110, 996147, 1⟩
theorem quad12_s4_l2_ok : checkLeaf quad12Spec quad12S4L2 false = true := rfl
def quad12S4L3 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), (-498074 : Int), (-249037 : Int), 1⟩
theorem quad12_s4_l3_ok : checkLeaf quad12Spec quad12S4L3 false = true := rfl
def quad12S4L4 : LeafBox := ⟨(-124519 : Int), 0, (-498074 : Int), (-249037 : Int), 1⟩
theorem quad12_s4_l4_ok : checkLeaf quad12Spec quad12S4L4 false = true := rfl
def quad12S4L5 : LeafBox := ⟨(-124519 : Int), 0, (-249037 : Int), 0, 0⟩
theorem quad12_s4_l5_ok : checkLeaf quad12Spec quad12S4L5 false = true := rfl
def quad12S4L6 : LeafBox := ⟨(-124519 : Int), 0, 0, 249036, 0⟩
theorem quad12_s4_l6_ok : checkLeaf quad12Spec quad12S4L6 false = true := rfl
def quad12S4L7 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 498073, 747110, 1⟩
theorem quad12_s4_l7_ok : checkLeaf quad12Spec quad12S4L7 false = true := rfl
def quad12S4L8 : LeafBox := ⟨(-124519 : Int), 0, 498073, 747110, 1⟩
theorem quad12_s4_l8_ok : checkLeaf quad12Spec quad12S4L8 false = true := rfl
def quad12S4L9 : LeafBox := ⟨0, 249036, (-747111 : Int), (-622593 : Int), 1⟩
theorem quad12_s4_l9_ok : checkLeaf quad12Spec quad12S4L9 false = true := rfl
def quad12S4L10 : LeafBox := ⟨0, 249036, (-622593 : Int), (-498074 : Int), 1⟩
theorem quad12_s4_l10_ok : checkLeaf quad12Spec quad12S4L10 false = true := rfl
def quad12S4L11 : LeafBox := ⟨0, 124518, 0, 249036, 0⟩
theorem quad12_s4_l11_ok : checkLeaf quad12Spec quad12S4L11 false = true := rfl

theorem quad12_shard_4_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard4Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L0 (quad12S4L1 :: (quad12S4L2 :: (quad12S4L3 :: (quad12S4L4 :: (quad12S4L5 :: (quad12S4L6 :: (quad12S4L7 :: (quad12S4L8 :: (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([])))))))))))) quad12_s4_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L1 (quad12S4L2 :: (quad12S4L3 :: (quad12S4L4 :: (quad12S4L5 :: (quad12S4L6 :: (quad12S4L7 :: (quad12S4L8 :: (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([]))))))))))) quad12_s4_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L2 (quad12S4L3 :: (quad12S4L4 :: (quad12S4L5 :: (quad12S4L6 :: (quad12S4L7 :: (quad12S4L8 :: (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([])))))))))) quad12_s4_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L3 (quad12S4L4 :: (quad12S4L5 :: (quad12S4L6 :: (quad12S4L7 :: (quad12S4L8 :: (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([]))))))))) quad12_s4_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L4 (quad12S4L5 :: (quad12S4L6 :: (quad12S4L7 :: (quad12S4L8 :: (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([])))))))) quad12_s4_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L5 (quad12S4L6 :: (quad12S4L7 :: (quad12S4L8 :: (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([]))))))) quad12_s4_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L6 (quad12S4L7 :: (quad12S4L8 :: (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([])))))) quad12_s4_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L7 (quad12S4L8 :: (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([]))))) quad12_s4_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L8 (quad12S4L9 :: (quad12S4L10 :: (quad12S4L11 :: ([])))) quad12_s4_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L9 (quad12S4L10 :: (quad12S4L11 :: ([]))) quad12_s4_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L10 (quad12S4L11 :: ([])) quad12_s4_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S4L11 ([]) quad12_s4_l11_ok rfl))))))))))))

end Wave3KernelReplay
