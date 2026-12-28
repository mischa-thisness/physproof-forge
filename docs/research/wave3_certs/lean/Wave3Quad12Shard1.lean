import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 1 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S1L0 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 0, 249036, 1⟩
theorem quad12_s1_l0_ok : checkLeaf quad12Spec quad12S1L0 false = true := rfl
def quad12S1L1 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 249036, 498073, 1⟩
theorem quad12_s1_l1_ok : checkLeaf quad12Spec quad12S1L1 false = true := rfl
def quad12S1L2 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 498073, 747110, 1⟩
theorem quad12_s1_l2_ok : checkLeaf quad12Spec quad12S1L2 false = true := rfl
def quad12S1L3 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem quad12_s1_l3_ok : checkLeaf quad12Spec quad12S1L3 false = true := rfl
def quad12S1L4 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-747111 : Int), (-498074 : Int), 1⟩
theorem quad12_s1_l4_ok : checkLeaf quad12Spec quad12S1L4 false = true := rfl
def quad12S1L5 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-498074 : Int), (-249037 : Int), 1⟩
theorem quad12_s1_l5_ok : checkLeaf quad12Spec quad12S1L5 false = true := rfl
def quad12S1L6 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-249037 : Int), 0, 1⟩
theorem quad12_s1_l6_ok : checkLeaf quad12Spec quad12S1L6 false = true := rfl
def quad12S1L7 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), 249036, 498073, 1⟩
theorem quad12_s1_l7_ok : checkLeaf quad12Spec quad12S1L7 false = true := rfl
def quad12S1L8 : LeafBox := ⟨(-249037 : Int), 0, (-996147 : Int), (-747111 : Int), 1⟩
theorem quad12_s1_l8_ok : checkLeaf quad12Spec quad12S1L8 false = true := rfl
def quad12S1L9 : LeafBox := ⟨(-249037 : Int), 0, (-747111 : Int), (-498074 : Int), 1⟩
theorem quad12_s1_l9_ok : checkLeaf quad12Spec quad12S1L9 false = true := rfl
def quad12S1L10 : LeafBox := ⟨(-249037 : Int), 0, 747110, 996147, 1⟩
theorem quad12_s1_l10_ok : checkLeaf quad12Spec quad12S1L10 false = true := rfl
def quad12S1L11 : LeafBox := ⟨0, 249036, (-996147 : Int), (-747111 : Int), 1⟩
theorem quad12_s1_l11_ok : checkLeaf quad12Spec quad12S1L11 false = true := rfl

theorem quad12_shard_1_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard1Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L0 (quad12S1L1 :: (quad12S1L2 :: (quad12S1L3 :: (quad12S1L4 :: (quad12S1L5 :: (quad12S1L6 :: (quad12S1L7 :: (quad12S1L8 :: (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([])))))))))))) quad12_s1_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L1 (quad12S1L2 :: (quad12S1L3 :: (quad12S1L4 :: (quad12S1L5 :: (quad12S1L6 :: (quad12S1L7 :: (quad12S1L8 :: (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([]))))))))))) quad12_s1_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L2 (quad12S1L3 :: (quad12S1L4 :: (quad12S1L5 :: (quad12S1L6 :: (quad12S1L7 :: (quad12S1L8 :: (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([])))))))))) quad12_s1_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L3 (quad12S1L4 :: (quad12S1L5 :: (quad12S1L6 :: (quad12S1L7 :: (quad12S1L8 :: (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([]))))))))) quad12_s1_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L4 (quad12S1L5 :: (quad12S1L6 :: (quad12S1L7 :: (quad12S1L8 :: (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([])))))))) quad12_s1_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L5 (quad12S1L6 :: (quad12S1L7 :: (quad12S1L8 :: (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([]))))))) quad12_s1_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L6 (quad12S1L7 :: (quad12S1L8 :: (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([])))))) quad12_s1_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L7 (quad12S1L8 :: (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([]))))) quad12_s1_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L8 (quad12S1L9 :: (quad12S1L10 :: (quad12S1L11 :: ([])))) quad12_s1_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L9 (quad12S1L10 :: (quad12S1L11 :: ([]))) quad12_s1_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L10 (quad12S1L11 :: ([])) quad12_s1_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S1L11 ([]) quad12_s1_l11_ok rfl))))))))))))

end Wave3KernelReplay
