import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 4 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S4L0 : LeafBox := ⟨498073, 747110, (-498074 : Int), (-249037 : Int), 1⟩
theorem maglev16_s4_l0_ok : checkLeaf maglev16Spec maglev16S4L0 false = true := rfl
def maglev16S4L1 : LeafBox := ⟨498073, 747110, (-249037 : Int), 0, 1⟩
theorem maglev16_s4_l1_ok : checkLeaf maglev16Spec maglev16S4L1 false = true := rfl
def maglev16S4L2 : LeafBox := ⟨498073, 747110, 0, 249036, 1⟩
theorem maglev16_s4_l2_ok : checkLeaf maglev16Spec maglev16S4L2 false = true := rfl
def maglev16S4L3 : LeafBox := ⟨498073, 747110, 249036, 498073, 2⟩
theorem maglev16_s4_l3_ok : checkLeaf maglev16Spec maglev16S4L3 false = true := rfl
def maglev16S4L4 : LeafBox := ⟨498073, 747110, 498073, 747110, 2⟩
theorem maglev16_s4_l4_ok : checkLeaf maglev16Spec maglev16S4L4 false = true := rfl
def maglev16S4L5 : LeafBox := ⟨498073, 747110, 747110, 996147, 2⟩
theorem maglev16_s4_l5_ok : checkLeaf maglev16Spec maglev16S4L5 false = true := rfl
def maglev16S4L6 : LeafBox := ⟨747110, 996147, (-996147 : Int), (-747111 : Int), 2⟩
theorem maglev16_s4_l6_ok : checkLeaf maglev16Spec maglev16S4L6 false = true := rfl
def maglev16S4L7 : LeafBox := ⟨747110, 996147, (-747111 : Int), (-498074 : Int), 2⟩
theorem maglev16_s4_l7_ok : checkLeaf maglev16Spec maglev16S4L7 false = true := rfl

theorem maglev16_shard_4_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard4Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S4L0 (maglev16S4L1 :: (maglev16S4L2 :: (maglev16S4L3 :: (maglev16S4L4 :: (maglev16S4L5 :: (maglev16S4L6 :: (maglev16S4L7 :: ([])))))))) maglev16_s4_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S4L1 (maglev16S4L2 :: (maglev16S4L3 :: (maglev16S4L4 :: (maglev16S4L5 :: (maglev16S4L6 :: (maglev16S4L7 :: ([]))))))) maglev16_s4_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S4L2 (maglev16S4L3 :: (maglev16S4L4 :: (maglev16S4L5 :: (maglev16S4L6 :: (maglev16S4L7 :: ([])))))) maglev16_s4_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S4L3 (maglev16S4L4 :: (maglev16S4L5 :: (maglev16S4L6 :: (maglev16S4L7 :: ([]))))) maglev16_s4_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S4L4 (maglev16S4L5 :: (maglev16S4L6 :: (maglev16S4L7 :: ([])))) maglev16_s4_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S4L5 (maglev16S4L6 :: (maglev16S4L7 :: ([]))) maglev16_s4_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S4L6 (maglev16S4L7 :: ([])) maglev16_s4_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S4L7 ([]) maglev16_s4_l7_ok rfl))))))))

end Wave3KernelReplay
