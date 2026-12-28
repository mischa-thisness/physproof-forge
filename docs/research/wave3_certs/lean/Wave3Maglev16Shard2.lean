import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 2 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S2L0 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-747111 : Int), (-498074 : Int), 1⟩
theorem maglev16_s2_l0_ok : checkLeaf maglev16Spec maglev16S2L0 false = true := rfl
def maglev16S2L1 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-498074 : Int), (-249037 : Int), 1⟩
theorem maglev16_s2_l1_ok : checkLeaf maglev16Spec maglev16S2L1 false = true := rfl
def maglev16S2L2 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-249037 : Int), 0, 1⟩
theorem maglev16_s2_l2_ok : checkLeaf maglev16Spec maglev16S2L2 false = true := rfl
def maglev16S2L3 : LeafBox := ⟨(-249037 : Int), 0, (-996147 : Int), (-747111 : Int), 1⟩
theorem maglev16_s2_l3_ok : checkLeaf maglev16Spec maglev16S2L3 false = true := rfl
def maglev16S2L4 : LeafBox := ⟨(-249037 : Int), 0, (-747111 : Int), (-498074 : Int), 1⟩
theorem maglev16_s2_l4_ok : checkLeaf maglev16Spec maglev16S2L4 false = true := rfl
def maglev16S2L5 : LeafBox := ⟨(-249037 : Int), 0, 498073, 747110, 1⟩
theorem maglev16_s2_l5_ok : checkLeaf maglev16Spec maglev16S2L5 false = true := rfl
def maglev16S2L6 : LeafBox := ⟨(-249037 : Int), 0, 747110, 996147, 1⟩
theorem maglev16_s2_l6_ok : checkLeaf maglev16Spec maglev16S2L6 false = true := rfl
def maglev16S2L7 : LeafBox := ⟨0, 249036, (-996147 : Int), (-747111 : Int), 1⟩
theorem maglev16_s2_l7_ok : checkLeaf maglev16Spec maglev16S2L7 false = true := rfl

theorem maglev16_shard_2_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard2Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S2L0 (maglev16S2L1 :: (maglev16S2L2 :: (maglev16S2L3 :: (maglev16S2L4 :: (maglev16S2L5 :: (maglev16S2L6 :: (maglev16S2L7 :: ([])))))))) maglev16_s2_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S2L1 (maglev16S2L2 :: (maglev16S2L3 :: (maglev16S2L4 :: (maglev16S2L5 :: (maglev16S2L6 :: (maglev16S2L7 :: ([]))))))) maglev16_s2_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S2L2 (maglev16S2L3 :: (maglev16S2L4 :: (maglev16S2L5 :: (maglev16S2L6 :: (maglev16S2L7 :: ([])))))) maglev16_s2_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S2L3 (maglev16S2L4 :: (maglev16S2L5 :: (maglev16S2L6 :: (maglev16S2L7 :: ([]))))) maglev16_s2_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S2L4 (maglev16S2L5 :: (maglev16S2L6 :: (maglev16S2L7 :: ([])))) maglev16_s2_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S2L5 (maglev16S2L6 :: (maglev16S2L7 :: ([]))) maglev16_s2_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S2L6 (maglev16S2L7 :: ([])) maglev16_s2_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S2L7 ([]) maglev16_s2_l7_ok rfl))))))))

end Wave3KernelReplay
