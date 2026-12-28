import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 7 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S7L0 : LeafBox := ⟨0, 249036, 373554, 498073, 1⟩
theorem maglev16_s7_l0_ok : checkLeaf maglev16Spec maglev16S7L0 false = true := rfl
def maglev16S7L1 : LeafBox := ⟨249036, 373554, (-996147 : Int), (-747111 : Int), 1⟩
theorem maglev16_s7_l1_ok : checkLeaf maglev16Spec maglev16S7L1 false = true := rfl
def maglev16S7L2 : LeafBox := ⟨373554, 498073, (-747111 : Int), (-498074 : Int), 1⟩
theorem maglev16_s7_l2_ok : checkLeaf maglev16Spec maglev16S7L2 false = true := rfl
def maglev16S7L3 : LeafBox := ⟨373554, 498073, (-498074 : Int), (-249037 : Int), 1⟩
theorem maglev16_s7_l3_ok : checkLeaf maglev16Spec maglev16S7L3 false = true := rfl
def maglev16S7L4 : LeafBox := ⟨373554, 498073, (-249037 : Int), 0, 1⟩
theorem maglev16_s7_l4_ok : checkLeaf maglev16Spec maglev16S7L4 false = true := rfl
def maglev16S7L5 : LeafBox := ⟨498073, 622591, (-996147 : Int), (-747111 : Int), 1⟩
theorem maglev16_s7_l5_ok : checkLeaf maglev16Spec maglev16S7L5 false = true := rfl
def maglev16S7L6 : LeafBox := ⟨622591, 747110, (-996147 : Int), (-747111 : Int), 2⟩
theorem maglev16_s7_l6_ok : checkLeaf maglev16Spec maglev16S7L6 false = true := rfl
def maglev16S7L7 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 0, 124518, 1⟩
theorem maglev16_s7_l7_ok : checkLeaf maglev16Spec maglev16S7L7 false = true := rfl

theorem maglev16_shard_7_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard7Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S7L0 (maglev16S7L1 :: (maglev16S7L2 :: (maglev16S7L3 :: (maglev16S7L4 :: (maglev16S7L5 :: (maglev16S7L6 :: (maglev16S7L7 :: ([])))))))) maglev16_s7_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S7L1 (maglev16S7L2 :: (maglev16S7L3 :: (maglev16S7L4 :: (maglev16S7L5 :: (maglev16S7L6 :: (maglev16S7L7 :: ([]))))))) maglev16_s7_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S7L2 (maglev16S7L3 :: (maglev16S7L4 :: (maglev16S7L5 :: (maglev16S7L6 :: (maglev16S7L7 :: ([])))))) maglev16_s7_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S7L3 (maglev16S7L4 :: (maglev16S7L5 :: (maglev16S7L6 :: (maglev16S7L7 :: ([]))))) maglev16_s7_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S7L4 (maglev16S7L5 :: (maglev16S7L6 :: (maglev16S7L7 :: ([])))) maglev16_s7_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S7L5 (maglev16S7L6 :: (maglev16S7L7 :: ([]))) maglev16_s7_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S7L6 (maglev16S7L7 :: ([])) maglev16_s7_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S7L7 ([]) maglev16_s7_l7_ok rfl))))))))

end Wave3KernelReplay
