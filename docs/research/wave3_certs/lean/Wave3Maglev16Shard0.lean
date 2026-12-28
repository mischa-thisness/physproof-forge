import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 0 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S0L0 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem maglev16_s0_l0_ok : checkLeaf maglev16Spec maglev16S0L0 false = true := rfl
def maglev16S0L1 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-747111 : Int), (-498074 : Int), 2⟩
theorem maglev16_s0_l1_ok : checkLeaf maglev16Spec maglev16S0L1 false = true := rfl
def maglev16S0L2 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-498074 : Int), (-249037 : Int), 2⟩
theorem maglev16_s0_l2_ok : checkLeaf maglev16Spec maglev16S0L2 false = true := rfl
def maglev16S0L3 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-249037 : Int), 0, 2⟩
theorem maglev16_s0_l3_ok : checkLeaf maglev16Spec maglev16S0L3 false = true := rfl
def maglev16S0L4 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 0, 249036, 2⟩
theorem maglev16_s0_l4_ok : checkLeaf maglev16Spec maglev16S0L4 false = true := rfl
def maglev16S0L5 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 249036, 498073, 2⟩
theorem maglev16_s0_l5_ok : checkLeaf maglev16Spec maglev16S0L5 false = true := rfl
def maglev16S0L6 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 498073, 747110, 2⟩
theorem maglev16_s0_l6_ok : checkLeaf maglev16Spec maglev16S0L6 false = true := rfl
def maglev16S0L7 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 747110, 996147, 2⟩
theorem maglev16_s0_l7_ok : checkLeaf maglev16Spec maglev16S0L7 false = true := rfl

theorem maglev16_shard_0_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard0Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S0L0 (maglev16S0L1 :: (maglev16S0L2 :: (maglev16S0L3 :: (maglev16S0L4 :: (maglev16S0L5 :: (maglev16S0L6 :: (maglev16S0L7 :: ([])))))))) maglev16_s0_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S0L1 (maglev16S0L2 :: (maglev16S0L3 :: (maglev16S0L4 :: (maglev16S0L5 :: (maglev16S0L6 :: (maglev16S0L7 :: ([]))))))) maglev16_s0_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S0L2 (maglev16S0L3 :: (maglev16S0L4 :: (maglev16S0L5 :: (maglev16S0L6 :: (maglev16S0L7 :: ([])))))) maglev16_s0_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S0L3 (maglev16S0L4 :: (maglev16S0L5 :: (maglev16S0L6 :: (maglev16S0L7 :: ([]))))) maglev16_s0_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S0L4 (maglev16S0L5 :: (maglev16S0L6 :: (maglev16S0L7 :: ([])))) maglev16_s0_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S0L5 (maglev16S0L6 :: (maglev16S0L7 :: ([]))) maglev16_s0_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S0L6 (maglev16S0L7 :: ([])) maglev16_s0_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S0L7 ([]) maglev16_s0_l7_ok rfl))))))))

end Wave3KernelReplay
