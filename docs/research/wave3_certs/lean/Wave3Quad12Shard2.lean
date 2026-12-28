import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 2 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S2L0 : LeafBox := ⟨0, 249036, 498073, 747110, 1⟩
theorem quad12_s2_l0_ok : checkLeaf quad12Spec quad12S2L0 false = true := rfl
def quad12S2L1 : LeafBox := ⟨0, 249036, 747110, 996147, 1⟩
theorem quad12_s2_l1_ok : checkLeaf quad12Spec quad12S2L1 false = true := rfl
def quad12S2L2 : LeafBox := ⟨249036, 498073, 0, 249036, 1⟩
theorem quad12_s2_l2_ok : checkLeaf quad12Spec quad12S2L2 false = true := rfl
def quad12S2L3 : LeafBox := ⟨249036, 498073, 249036, 498073, 1⟩
theorem quad12_s2_l3_ok : checkLeaf quad12Spec quad12S2L3 false = true := rfl
def quad12S2L4 : LeafBox := ⟨249036, 498073, 498073, 747110, 1⟩
theorem quad12_s2_l4_ok : checkLeaf quad12Spec quad12S2L4 false = true := rfl
def quad12S2L5 : LeafBox := ⟨249036, 498073, 747110, 996147, 2⟩
theorem quad12_s2_l5_ok : checkLeaf quad12Spec quad12S2L5 false = true := rfl
def quad12S2L6 : LeafBox := ⟨498073, 747110, (-747111 : Int), (-498074 : Int), 1⟩
theorem quad12_s2_l6_ok : checkLeaf quad12Spec quad12S2L6 false = true := rfl
def quad12S2L7 : LeafBox := ⟨498073, 747110, (-498074 : Int), (-249037 : Int), 1⟩
theorem quad12_s2_l7_ok : checkLeaf quad12Spec quad12S2L7 false = true := rfl
def quad12S2L8 : LeafBox := ⟨498073, 747110, (-249037 : Int), 0, 1⟩
theorem quad12_s2_l8_ok : checkLeaf quad12Spec quad12S2L8 false = true := rfl
def quad12S2L9 : LeafBox := ⟨498073, 747110, 0, 249036, 1⟩
theorem quad12_s2_l9_ok : checkLeaf quad12Spec quad12S2L9 false = true := rfl
def quad12S2L10 : LeafBox := ⟨498073, 747110, 249036, 498073, 2⟩
theorem quad12_s2_l10_ok : checkLeaf quad12Spec quad12S2L10 false = true := rfl
def quad12S2L11 : LeafBox := ⟨498073, 747110, 498073, 747110, 2⟩
theorem quad12_s2_l11_ok : checkLeaf quad12Spec quad12S2L11 false = true := rfl

theorem quad12_shard_2_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard2Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L0 (quad12S2L1 :: (quad12S2L2 :: (quad12S2L3 :: (quad12S2L4 :: (quad12S2L5 :: (quad12S2L6 :: (quad12S2L7 :: (quad12S2L8 :: (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([])))))))))))) quad12_s2_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L1 (quad12S2L2 :: (quad12S2L3 :: (quad12S2L4 :: (quad12S2L5 :: (quad12S2L6 :: (quad12S2L7 :: (quad12S2L8 :: (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([]))))))))))) quad12_s2_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L2 (quad12S2L3 :: (quad12S2L4 :: (quad12S2L5 :: (quad12S2L6 :: (quad12S2L7 :: (quad12S2L8 :: (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([])))))))))) quad12_s2_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L3 (quad12S2L4 :: (quad12S2L5 :: (quad12S2L6 :: (quad12S2L7 :: (quad12S2L8 :: (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([]))))))))) quad12_s2_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L4 (quad12S2L5 :: (quad12S2L6 :: (quad12S2L7 :: (quad12S2L8 :: (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([])))))))) quad12_s2_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L5 (quad12S2L6 :: (quad12S2L7 :: (quad12S2L8 :: (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([]))))))) quad12_s2_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L6 (quad12S2L7 :: (quad12S2L8 :: (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([])))))) quad12_s2_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L7 (quad12S2L8 :: (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([]))))) quad12_s2_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L8 (quad12S2L9 :: (quad12S2L10 :: (quad12S2L11 :: ([])))) quad12_s2_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L9 (quad12S2L10 :: (quad12S2L11 :: ([]))) quad12_s2_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L10 (quad12S2L11 :: ([])) quad12_s2_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S2L11 ([]) quad12_s2_l11_ok rfl))))))))))))

end Wave3KernelReplay
