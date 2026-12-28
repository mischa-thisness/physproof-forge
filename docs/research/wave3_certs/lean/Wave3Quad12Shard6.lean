import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 6 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S6L0 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), (-249037 : Int), (-124519 : Int), 1⟩
theorem quad12_s6_l0_ok : checkLeaf quad12Spec quad12S6L0 false = true := rfl
def quad12S6L1 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 124518, 249036, 0⟩
theorem quad12_s6_l1_ok : checkLeaf quad12Spec quad12S6L1 false = true := rfl
def quad12S6L2 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 249036, 373554, 0⟩
theorem quad12_s6_l2_ok : checkLeaf quad12Spec quad12S6L2 false = true := rfl
def quad12S6L3 : LeafBox := ⟨(-124519 : Int), 0, 249036, 373554, 0⟩
theorem quad12_s6_l3_ok : checkLeaf quad12Spec quad12S6L3 false = true := rfl
def quad12S6L4 : LeafBox := ⟨(-124519 : Int), 0, 373554, 498073, 1⟩
theorem quad12_s6_l4_ok : checkLeaf quad12Spec quad12S6L4 false = true := rfl
def quad12S6L5 : LeafBox := ⟨0, 124518, (-498074 : Int), (-373556 : Int), 1⟩
theorem quad12_s6_l5_ok : checkLeaf quad12Spec quad12S6L5 false = true := rfl
def quad12S6L6 : LeafBox := ⟨0, 124518, (-373556 : Int), (-249037 : Int), 0⟩
theorem quad12_s6_l6_ok : checkLeaf quad12Spec quad12S6L6 false = true := rfl
def quad12S6L7 : LeafBox := ⟨124518, 249036, (-373556 : Int), (-249037 : Int), 0⟩
theorem quad12_s6_l7_ok : checkLeaf quad12Spec quad12S6L7 false = true := rfl
def quad12S6L8 : LeafBox := ⟨0, 124518, (-249037 : Int), (-124519 : Int), 0⟩
theorem quad12_s6_l8_ok : checkLeaf quad12Spec quad12S6L8 false = true := rfl
def quad12S6L9 : LeafBox := ⟨124518, 249036, (-249037 : Int), (-124519 : Int), 0⟩
theorem quad12_s6_l9_ok : checkLeaf quad12Spec quad12S6L9 false = true := rfl
def quad12S6L10 : LeafBox := ⟨0, 124518, (-124519 : Int), 0, 0⟩
theorem quad12_s6_l10_ok : checkLeaf quad12Spec quad12S6L10 false = true := rfl
def quad12S6L11 : LeafBox := ⟨124518, 249036, 124518, 249036, 1⟩
theorem quad12_s6_l11_ok : checkLeaf quad12Spec quad12S6L11 false = true := rfl

theorem quad12_shard_6_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard6Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L0 (quad12S6L1 :: (quad12S6L2 :: (quad12S6L3 :: (quad12S6L4 :: (quad12S6L5 :: (quad12S6L6 :: (quad12S6L7 :: (quad12S6L8 :: (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([])))))))))))) quad12_s6_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L1 (quad12S6L2 :: (quad12S6L3 :: (quad12S6L4 :: (quad12S6L5 :: (quad12S6L6 :: (quad12S6L7 :: (quad12S6L8 :: (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([]))))))))))) quad12_s6_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L2 (quad12S6L3 :: (quad12S6L4 :: (quad12S6L5 :: (quad12S6L6 :: (quad12S6L7 :: (quad12S6L8 :: (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([])))))))))) quad12_s6_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L3 (quad12S6L4 :: (quad12S6L5 :: (quad12S6L6 :: (quad12S6L7 :: (quad12S6L8 :: (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([]))))))))) quad12_s6_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L4 (quad12S6L5 :: (quad12S6L6 :: (quad12S6L7 :: (quad12S6L8 :: (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([])))))))) quad12_s6_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L5 (quad12S6L6 :: (quad12S6L7 :: (quad12S6L8 :: (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([]))))))) quad12_s6_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L6 (quad12S6L7 :: (quad12S6L8 :: (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([])))))) quad12_s6_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L7 (quad12S6L8 :: (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([]))))) quad12_s6_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L8 (quad12S6L9 :: (quad12S6L10 :: (quad12S6L11 :: ([])))) quad12_s6_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L9 (quad12S6L10 :: (quad12S6L11 :: ([]))) quad12_s6_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L10 (quad12S6L11 :: ([])) quad12_s6_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S6L11 ([]) quad12_s6_l11_ok rfl))))))))))))

end Wave3KernelReplay
