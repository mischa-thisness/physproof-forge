import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 0 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S0L0 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem quad12_s0_l0_ok : checkLeaf quad12Spec quad12S0L0 false = true := rfl
def quad12S0L1 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-747111 : Int), (-498074 : Int), 2⟩
theorem quad12_s0_l1_ok : checkLeaf quad12Spec quad12S0L1 false = true := rfl
def quad12S0L2 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-498074 : Int), (-249037 : Int), 2⟩
theorem quad12_s0_l2_ok : checkLeaf quad12Spec quad12S0L2 false = true := rfl
def quad12S0L3 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-249037 : Int), 0, 2⟩
theorem quad12_s0_l3_ok : checkLeaf quad12Spec quad12S0L3 false = true := rfl
def quad12S0L4 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 0, 249036, 2⟩
theorem quad12_s0_l4_ok : checkLeaf quad12Spec quad12S0L4 false = true := rfl
def quad12S0L5 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 249036, 498073, 2⟩
theorem quad12_s0_l5_ok : checkLeaf quad12Spec quad12S0L5 false = true := rfl
def quad12S0L6 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 498073, 747110, 2⟩
theorem quad12_s0_l6_ok : checkLeaf quad12Spec quad12S0L6 false = true := rfl
def quad12S0L7 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 747110, 996147, 2⟩
theorem quad12_s0_l7_ok : checkLeaf quad12Spec quad12S0L7 false = true := rfl
def quad12S0L8 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem quad12_s0_l8_ok : checkLeaf quad12Spec quad12S0L8 false = true := rfl
def quad12S0L9 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-747111 : Int), (-498074 : Int), 2⟩
theorem quad12_s0_l9_ok : checkLeaf quad12Spec quad12S0L9 false = true := rfl
def quad12S0L10 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-498074 : Int), (-249037 : Int), 2⟩
theorem quad12_s0_l10_ok : checkLeaf quad12Spec quad12S0L10 false = true := rfl
def quad12S0L11 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-249037 : Int), 0, 1⟩
theorem quad12_s0_l11_ok : checkLeaf quad12Spec quad12S0L11 false = true := rfl

theorem quad12_shard_0_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard0Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L0 (quad12S0L1 :: (quad12S0L2 :: (quad12S0L3 :: (quad12S0L4 :: (quad12S0L5 :: (quad12S0L6 :: (quad12S0L7 :: (quad12S0L8 :: (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([])))))))))))) quad12_s0_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L1 (quad12S0L2 :: (quad12S0L3 :: (quad12S0L4 :: (quad12S0L5 :: (quad12S0L6 :: (quad12S0L7 :: (quad12S0L8 :: (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([]))))))))))) quad12_s0_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L2 (quad12S0L3 :: (quad12S0L4 :: (quad12S0L5 :: (quad12S0L6 :: (quad12S0L7 :: (quad12S0L8 :: (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([])))))))))) quad12_s0_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L3 (quad12S0L4 :: (quad12S0L5 :: (quad12S0L6 :: (quad12S0L7 :: (quad12S0L8 :: (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([]))))))))) quad12_s0_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L4 (quad12S0L5 :: (quad12S0L6 :: (quad12S0L7 :: (quad12S0L8 :: (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([])))))))) quad12_s0_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L5 (quad12S0L6 :: (quad12S0L7 :: (quad12S0L8 :: (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([]))))))) quad12_s0_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L6 (quad12S0L7 :: (quad12S0L8 :: (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([])))))) quad12_s0_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L7 (quad12S0L8 :: (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([]))))) quad12_s0_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L8 (quad12S0L9 :: (quad12S0L10 :: (quad12S0L11 :: ([])))) quad12_s0_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L9 (quad12S0L10 :: (quad12S0L11 :: ([]))) quad12_s0_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L10 (quad12S0L11 :: ([])) quad12_s0_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S0L11 ([]) quad12_s0_l11_ok rfl))))))))))))

end Wave3KernelReplay
