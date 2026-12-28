import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 11 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S11L0 : LeafBox := ⟨249036, 373554, (-747111 : Int), (-622593 : Int), 1⟩
theorem maglev16_s11_l0_ok : checkLeaf maglev16Spec maglev16S11L0 false = true := rfl
def maglev16S11L1 : LeafBox := ⟨249036, 373554, (-498074 : Int), (-373556 : Int), 1⟩
theorem maglev16_s11_l1_ok : checkLeaf maglev16Spec maglev16S11L1 false = true := rfl
def maglev16S11L2 : LeafBox := ⟨249036, 373554, (-373556 : Int), (-249037 : Int), 1⟩
theorem maglev16_s11_l2_ok : checkLeaf maglev16Spec maglev16S11L2 false = true := rfl
def maglev16S11L3 : LeafBox := ⟨249036, 373554, (-249037 : Int), (-124519 : Int), 1⟩
theorem maglev16_s11_l3_ok : checkLeaf maglev16Spec maglev16S11L3 false = true := rfl
def maglev16S11L4 : LeafBox := ⟨249036, 373554, (-124519 : Int), 0, 1⟩
theorem maglev16_s11_l4_ok : checkLeaf maglev16Spec maglev16S11L4 false = true := rfl
def maglev16S11L5 : LeafBox := ⟨(-373556 : Int), (-311297 : Int), 498073, 622591, 1⟩
theorem maglev16_s11_l5_ok : checkLeaf maglev16Spec maglev16S11L5 false = true := rfl
def maglev16S11L6 : LeafBox := ⟨(-311297 : Int), (-249037 : Int), 498073, 622591, 1⟩
theorem maglev16_s11_l6_ok : checkLeaf maglev16Spec maglev16S11L6 false = true := rfl
def maglev16S11L7 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), (-124519 : Int), (-62260 : Int), 1⟩
theorem maglev16_s11_l7_ok : checkLeaf maglev16Spec maglev16S11L7 false = true := rfl

theorem maglev16_shard_11_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard11Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S11L0 (maglev16S11L1 :: (maglev16S11L2 :: (maglev16S11L3 :: (maglev16S11L4 :: (maglev16S11L5 :: (maglev16S11L6 :: (maglev16S11L7 :: ([])))))))) maglev16_s11_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S11L1 (maglev16S11L2 :: (maglev16S11L3 :: (maglev16S11L4 :: (maglev16S11L5 :: (maglev16S11L6 :: (maglev16S11L7 :: ([]))))))) maglev16_s11_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S11L2 (maglev16S11L3 :: (maglev16S11L4 :: (maglev16S11L5 :: (maglev16S11L6 :: (maglev16S11L7 :: ([])))))) maglev16_s11_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S11L3 (maglev16S11L4 :: (maglev16S11L5 :: (maglev16S11L6 :: (maglev16S11L7 :: ([]))))) maglev16_s11_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S11L4 (maglev16S11L5 :: (maglev16S11L6 :: (maglev16S11L7 :: ([])))) maglev16_s11_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S11L5 (maglev16S11L6 :: (maglev16S11L7 :: ([]))) maglev16_s11_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S11L6 (maglev16S11L7 :: ([])) maglev16_s11_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S11L7 ([]) maglev16_s11_l7_ok rfl))))))))

end Wave3KernelReplay
