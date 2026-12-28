import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 5 — Pure CIC_0 forward-invariance replay of 12 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S5L0 : LeafBox := ⟨0, 249036, 373554, 498073, 1⟩
theorem quad12_s5_l0_ok : checkLeaf quad12Spec quad12S5L0 false = true := rfl
def quad12S5L1 : LeafBox := ⟨249036, 373554, (-996147 : Int), (-747111 : Int), 1⟩
theorem quad12_s5_l1_ok : checkLeaf quad12Spec quad12S5L1 false = true := rfl
def quad12S5L2 : LeafBox := ⟨373554, 498073, (-747111 : Int), (-498074 : Int), 1⟩
theorem quad12_s5_l2_ok : checkLeaf quad12Spec quad12S5L2 false = true := rfl
def quad12S5L3 : LeafBox := ⟨249036, 373554, (-498074 : Int), (-249037 : Int), 1⟩
theorem quad12_s5_l3_ok : checkLeaf quad12Spec quad12S5L3 false = true := rfl
def quad12S5L4 : LeafBox := ⟨373554, 498073, (-498074 : Int), (-249037 : Int), 1⟩
theorem quad12_s5_l4_ok : checkLeaf quad12Spec quad12S5L4 false = true := rfl
def quad12S5L5 : LeafBox := ⟨249036, 373554, (-249037 : Int), 0, 1⟩
theorem quad12_s5_l5_ok : checkLeaf quad12Spec quad12S5L5 false = true := rfl
def quad12S5L6 : LeafBox := ⟨373554, 498073, (-249037 : Int), 0, 1⟩
theorem quad12_s5_l6_ok : checkLeaf quad12Spec quad12S5L6 false = true := rfl
def quad12S5L7 : LeafBox := ⟨498073, 622591, (-996147 : Int), (-747111 : Int), 1⟩
theorem quad12_s5_l7_ok : checkLeaf quad12Spec quad12S5L7 false = true := rfl
def quad12S5L8 : LeafBox := ⟨622591, 747110, (-996147 : Int), (-747111 : Int), 2⟩
theorem quad12_s5_l8_ok : checkLeaf quad12Spec quad12S5L8 false = true := rfl
def quad12S5L9 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 622591, 747110, 1⟩
theorem quad12_s5_l9_ok : checkLeaf quad12Spec quad12S5L9 false = true := rfl
def quad12S5L10 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 747110, 871628, 1⟩
theorem quad12_s5_l10_ok : checkLeaf quad12Spec quad12S5L10 false = true := rfl
def quad12S5L11 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 871628, 996147, 1⟩
theorem quad12_s5_l11_ok : checkLeaf quad12Spec quad12S5L11 false = true := rfl

theorem quad12_shard_5_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard5Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L0 (quad12S5L1 :: (quad12S5L2 :: (quad12S5L3 :: (quad12S5L4 :: (quad12S5L5 :: (quad12S5L6 :: (quad12S5L7 :: (quad12S5L8 :: (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([])))))))))))) quad12_s5_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L1 (quad12S5L2 :: (quad12S5L3 :: (quad12S5L4 :: (quad12S5L5 :: (quad12S5L6 :: (quad12S5L7 :: (quad12S5L8 :: (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([]))))))))))) quad12_s5_l1_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L2 (quad12S5L3 :: (quad12S5L4 :: (quad12S5L5 :: (quad12S5L6 :: (quad12S5L7 :: (quad12S5L8 :: (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([])))))))))) quad12_s5_l2_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L3 (quad12S5L4 :: (quad12S5L5 :: (quad12S5L6 :: (quad12S5L7 :: (quad12S5L8 :: (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([]))))))))) quad12_s5_l3_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L4 (quad12S5L5 :: (quad12S5L6 :: (quad12S5L7 :: (quad12S5L8 :: (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([])))))))) quad12_s5_l4_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L5 (quad12S5L6 :: (quad12S5L7 :: (quad12S5L8 :: (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([]))))))) quad12_s5_l5_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L6 (quad12S5L7 :: (quad12S5L8 :: (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([])))))) quad12_s5_l6_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L7 (quad12S5L8 :: (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([]))))) quad12_s5_l7_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L8 (quad12S5L9 :: (quad12S5L10 :: (quad12S5L11 :: ([])))) quad12_s5_l8_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L9 (quad12S5L10 :: (quad12S5L11 :: ([]))) quad12_s5_l9_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L10 (quad12S5L11 :: ([])) quad12_s5_l10_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S5L11 ([]) quad12_s5_l11_ok rfl))))))))))))

end Wave3KernelReplay
