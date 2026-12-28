import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 1 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S1L0 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem maglev16_s1_l0_ok : checkLeaf maglev16Spec maglev16S1L0 false = true := rfl
def maglev16S1L1 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-747111 : Int), (-498074 : Int), 2⟩
theorem maglev16_s1_l1_ok : checkLeaf maglev16Spec maglev16S1L1 false = true := rfl
def maglev16S1L2 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-498074 : Int), (-249037 : Int), 2⟩
theorem maglev16_s1_l2_ok : checkLeaf maglev16Spec maglev16S1L2 false = true := rfl
def maglev16S1L3 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-249037 : Int), 0, 1⟩
theorem maglev16_s1_l3_ok : checkLeaf maglev16Spec maglev16S1L3 false = true := rfl
def maglev16S1L4 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 0, 249036, 1⟩
theorem maglev16_s1_l4_ok : checkLeaf maglev16Spec maglev16S1L4 false = true := rfl
def maglev16S1L5 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 249036, 498073, 1⟩
theorem maglev16_s1_l5_ok : checkLeaf maglev16Spec maglev16S1L5 false = true := rfl
def maglev16S1L6 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 498073, 747110, 1⟩
theorem maglev16_s1_l6_ok : checkLeaf maglev16Spec maglev16S1L6 false = true := rfl
def maglev16S1L7 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem maglev16_s1_l7_ok : checkLeaf maglev16Spec maglev16S1L7 false = true := rfl

theorem maglev16_shard_1_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard1Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S1L0 (maglev16S1L1 :: (maglev16S1L2 :: (maglev16S1L3 :: (maglev16S1L4 :: (maglev16S1L5 :: (maglev16S1L6 :: (maglev16S1L7 :: ([])))))))) maglev16_s1_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S1L1 (maglev16S1L2 :: (maglev16S1L3 :: (maglev16S1L4 :: (maglev16S1L5 :: (maglev16S1L6 :: (maglev16S1L7 :: ([]))))))) maglev16_s1_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S1L2 (maglev16S1L3 :: (maglev16S1L4 :: (maglev16S1L5 :: (maglev16S1L6 :: (maglev16S1L7 :: ([])))))) maglev16_s1_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S1L3 (maglev16S1L4 :: (maglev16S1L5 :: (maglev16S1L6 :: (maglev16S1L7 :: ([]))))) maglev16_s1_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S1L4 (maglev16S1L5 :: (maglev16S1L6 :: (maglev16S1L7 :: ([])))) maglev16_s1_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S1L5 (maglev16S1L6 :: (maglev16S1L7 :: ([]))) maglev16_s1_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S1L6 (maglev16S1L7 :: ([])) maglev16_s1_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S1L7 ([]) maglev16_s1_l7_ok rfl))))))))

end Wave3KernelReplay
