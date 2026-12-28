import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 7 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S7L0 : LeafBox := ⟨0, 124518, 249036, 373554, 1⟩
theorem quad12_s7_l0_ok : checkLeaf quad12Spec quad12S7L0 false = true := rfl
def quad12S7L1 : LeafBox := ⟨124518, 249036, 249036, 373554, 1⟩
theorem quad12_s7_l1_ok : checkLeaf quad12Spec quad12S7L1 false = true := rfl
def quad12S7L2 : LeafBox := ⟨373554, 498073, (-996147 : Int), (-871629 : Int), 1⟩
theorem quad12_s7_l2_ok : checkLeaf quad12Spec quad12S7L2 false = true := rfl
def quad12S7L3 : LeafBox := ⟨373554, 498073, (-871629 : Int), (-747111 : Int), 1⟩
theorem quad12_s7_l3_ok : checkLeaf quad12Spec quad12S7L3 false = true := rfl
def quad12S7L4 : LeafBox := ⟨249036, 373554, (-747111 : Int), (-622593 : Int), 1⟩
theorem quad12_s7_l4_ok : checkLeaf quad12Spec quad12S7L4 false = true := rfl
def quad12S7L5 : LeafBox := ⟨(-373556 : Int), (-311297 : Int), 498073, 622591, 1⟩
theorem quad12_s7_l5_ok : checkLeaf quad12Spec quad12S7L5 false = true := rfl
def quad12S7L6 : LeafBox := ⟨(-311297 : Int), (-249037 : Int), 498073, 622591, 1⟩
theorem quad12_s7_l6_ok : checkLeaf quad12Spec quad12S7L6 false = true := rfl
def quad12S7L7 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), (-124519 : Int), (-62260 : Int), 1⟩
theorem quad12_s7_l7_ok : checkLeaf quad12Spec quad12S7L7 false = true := rfl
def quad12S7L8 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), 0, 124518, 1⟩
theorem quad12_s7_l8_ok : checkLeaf quad12Spec quad12S7L8 false = true := rfl
def quad12S7L9 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), 0, 124518, 0⟩
theorem quad12_s7_l9_ok : checkLeaf quad12Spec quad12S7L9 false = true := rfl
def quad12S7L10 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 435813, 498073, 1⟩
theorem quad12_s7_l10_ok : checkLeaf quad12Spec quad12S7L10 false = true := rfl
def quad12S7L11 : LeafBox := ⟨124518, 186777, (-498074 : Int), (-373556 : Int), 0⟩
theorem quad12_s7_l11_ok : checkLeaf quad12Spec quad12S7L11 false = true := rfl

theorem quad12_shard_7_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard7Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L0 (quad12S7L1 :: (quad12S7L2 :: (quad12S7L3 :: (quad12S7L4 :: (quad12S7L5 :: (quad12S7L6 :: (quad12S7L7 :: (quad12S7L8 :: (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([])))))))))))) quad12_s7_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L1 (quad12S7L2 :: (quad12S7L3 :: (quad12S7L4 :: (quad12S7L5 :: (quad12S7L6 :: (quad12S7L7 :: (quad12S7L8 :: (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([]))))))))))) quad12_s7_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L2 (quad12S7L3 :: (quad12S7L4 :: (quad12S7L5 :: (quad12S7L6 :: (quad12S7L7 :: (quad12S7L8 :: (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([])))))))))) quad12_s7_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L3 (quad12S7L4 :: (quad12S7L5 :: (quad12S7L6 :: (quad12S7L7 :: (quad12S7L8 :: (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([]))))))))) quad12_s7_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L4 (quad12S7L5 :: (quad12S7L6 :: (quad12S7L7 :: (quad12S7L8 :: (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([])))))))) quad12_s7_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L5 (quad12S7L6 :: (quad12S7L7 :: (quad12S7L8 :: (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([]))))))) quad12_s7_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L6 (quad12S7L7 :: (quad12S7L8 :: (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([])))))) quad12_s7_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L7 (quad12S7L8 :: (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([]))))) quad12_s7_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L8 (quad12S7L9 :: (quad12S7L10 :: (quad12S7L11 :: ([])))) quad12_s7_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L9 (quad12S7L10 :: (quad12S7L11 :: ([]))) quad12_s7_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L10 (quad12S7L11 :: ([])) quad12_s7_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S7L11 ([]) quad12_s7_l11_ok rfl))))))))))))

end Wave3KernelReplay
