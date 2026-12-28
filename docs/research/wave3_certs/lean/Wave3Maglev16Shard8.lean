import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 8 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S8L0 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 124518, 249036, 1⟩
theorem maglev16_s8_l0_ok : checkLeaf maglev16Spec maglev16S8L0 false = true := rfl
def maglev16S8L1 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 249036, 373554, 1⟩
theorem maglev16_s8_l1_ok : checkLeaf maglev16Spec maglev16S8L1 false = true := rfl
def maglev16S8L2 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 373554, 498073, 1⟩
theorem maglev16_s8_l2_ok : checkLeaf maglev16Spec maglev16S8L2 false = true := rfl
def maglev16S8L3 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 622591, 747110, 1⟩
theorem maglev16_s8_l3_ok : checkLeaf maglev16Spec maglev16S8L3 false = true := rfl
def maglev16S8L4 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 747110, 871628, 1⟩
theorem maglev16_s8_l4_ok : checkLeaf maglev16Spec maglev16S8L4 false = true := rfl
def maglev16S8L5 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 871628, 996147, 1⟩
theorem maglev16_s8_l5_ok : checkLeaf maglev16Spec maglev16S8L5 false = true := rfl
def maglev16S8L6 : LeafBox := ⟨(-124519 : Int), 0, (-498074 : Int), (-373556 : Int), 1⟩
theorem maglev16_s8_l6_ok : checkLeaf maglev16Spec maglev16S8L6 false = true := rfl
def maglev16S8L7 : LeafBox := ⟨(-124519 : Int), 0, (-373556 : Int), (-249037 : Int), 1⟩
theorem maglev16_s8_l7_ok : checkLeaf maglev16Spec maglev16S8L7 false = true := rfl

theorem maglev16_shard_8_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard8Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S8L0 (maglev16S8L1 :: (maglev16S8L2 :: (maglev16S8L3 :: (maglev16S8L4 :: (maglev16S8L5 :: (maglev16S8L6 :: (maglev16S8L7 :: ([])))))))) maglev16_s8_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S8L1 (maglev16S8L2 :: (maglev16S8L3 :: (maglev16S8L4 :: (maglev16S8L5 :: (maglev16S8L6 :: (maglev16S8L7 :: ([]))))))) maglev16_s8_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S8L2 (maglev16S8L3 :: (maglev16S8L4 :: (maglev16S8L5 :: (maglev16S8L6 :: (maglev16S8L7 :: ([])))))) maglev16_s8_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S8L3 (maglev16S8L4 :: (maglev16S8L5 :: (maglev16S8L6 :: (maglev16S8L7 :: ([]))))) maglev16_s8_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S8L4 (maglev16S8L5 :: (maglev16S8L6 :: (maglev16S8L7 :: ([])))) maglev16_s8_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S8L5 (maglev16S8L6 :: (maglev16S8L7 :: ([]))) maglev16_s8_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S8L6 (maglev16S8L7 :: ([])) maglev16_s8_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S8L7 ([]) maglev16_s8_l7_ok rfl))))))))

end Wave3KernelReplay
