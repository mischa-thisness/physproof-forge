import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 13 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S13L0 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), (-62260 : Int), 0, 1⟩
theorem maglev16_s13_l0_ok : checkLeaf maglev16Spec maglev16S13L0 false = true := rfl
def maglev16S13L1 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), (-62260 : Int), 0, 0⟩
theorem maglev16_s13_l1_ok : checkLeaf maglev16Spec maglev16S13L1 false = true := rfl
def maglev16S13L2 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), 373554, 435813, 1⟩
theorem maglev16_s13_l2_ok : checkLeaf maglev16Spec maglev16S13L2 false = true := rfl
def maglev16S13L3 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), 373554, 435813, 0⟩
theorem maglev16_s13_l3_ok : checkLeaf maglev16Spec maglev16S13L3 false = true := rfl
def maglev16S13L4 : LeafBox := ⟨186777, 249036, (-498074 : Int), (-435815 : Int), 1⟩
theorem maglev16_s13_l4_ok : checkLeaf maglev16Spec maglev16S13L4 false = true := rfl
def maglev16S13L5 : LeafBox := ⟨186777, 249036, (-435815 : Int), (-373556 : Int), 1⟩
theorem maglev16_s13_l5_ok : checkLeaf maglev16Spec maglev16S13L5 false = true := rfl
def maglev16S13L6 : LeafBox := ⟨124518, 186777, (-124519 : Int), (-62260 : Int), 0⟩
theorem maglev16_s13_l6_ok : checkLeaf maglev16Spec maglev16S13L6 false = true := rfl
def maglev16S13L7 : LeafBox := ⟨186777, 249036, (-124519 : Int), (-62260 : Int), 1⟩
theorem maglev16_s13_l7_ok : checkLeaf maglev16Spec maglev16S13L7 false = true := rfl

theorem maglev16_shard_13_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard13Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S13L0 (maglev16S13L1 :: (maglev16S13L2 :: (maglev16S13L3 :: (maglev16S13L4 :: (maglev16S13L5 :: (maglev16S13L6 :: (maglev16S13L7 :: ([])))))))) maglev16_s13_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S13L1 (maglev16S13L2 :: (maglev16S13L3 :: (maglev16S13L4 :: (maglev16S13L5 :: (maglev16S13L6 :: (maglev16S13L7 :: ([]))))))) maglev16_s13_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S13L2 (maglev16S13L3 :: (maglev16S13L4 :: (maglev16S13L5 :: (maglev16S13L6 :: (maglev16S13L7 :: ([])))))) maglev16_s13_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S13L3 (maglev16S13L4 :: (maglev16S13L5 :: (maglev16S13L6 :: (maglev16S13L7 :: ([]))))) maglev16_s13_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S13L4 (maglev16S13L5 :: (maglev16S13L6 :: (maglev16S13L7 :: ([])))) maglev16_s13_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S13L5 (maglev16S13L6 :: (maglev16S13L7 :: ([]))) maglev16_s13_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S13L6 (maglev16S13L7 :: ([])) maglev16_s13_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S13L7 ([]) maglev16_s13_l7_ok rfl))))))))

end Wave3KernelReplay
