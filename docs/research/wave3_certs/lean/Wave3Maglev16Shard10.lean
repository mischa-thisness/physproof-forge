import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 10 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S10L0 : LeafBox := ⟨0, 124518, (-249037 : Int), (-124519 : Int), 0⟩
theorem maglev16_s10_l0_ok : checkLeaf maglev16Spec maglev16S10L0 false = true := rfl
def maglev16S10L1 : LeafBox := ⟨124518, 249036, (-249037 : Int), (-124519 : Int), 0⟩
theorem maglev16_s10_l1_ok : checkLeaf maglev16Spec maglev16S10L1 false = true := rfl
def maglev16S10L2 : LeafBox := ⟨0, 124518, (-124519 : Int), 0, 0⟩
theorem maglev16_s10_l2_ok : checkLeaf maglev16Spec maglev16S10L2 false = true := rfl
def maglev16S10L3 : LeafBox := ⟨124518, 249036, 124518, 249036, 1⟩
theorem maglev16_s10_l3_ok : checkLeaf maglev16Spec maglev16S10L3 false = true := rfl
def maglev16S10L4 : LeafBox := ⟨0, 124518, 249036, 373554, 1⟩
theorem maglev16_s10_l4_ok : checkLeaf maglev16Spec maglev16S10L4 false = true := rfl
def maglev16S10L5 : LeafBox := ⟨124518, 249036, 249036, 373554, 1⟩
theorem maglev16_s10_l5_ok : checkLeaf maglev16Spec maglev16S10L5 false = true := rfl
def maglev16S10L6 : LeafBox := ⟨373554, 498073, (-996147 : Int), (-871629 : Int), 1⟩
theorem maglev16_s10_l6_ok : checkLeaf maglev16Spec maglev16S10L6 false = true := rfl
def maglev16S10L7 : LeafBox := ⟨373554, 498073, (-871629 : Int), (-747111 : Int), 1⟩
theorem maglev16_s10_l7_ok : checkLeaf maglev16Spec maglev16S10L7 false = true := rfl

theorem maglev16_shard_10_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard10Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S10L0 (maglev16S10L1 :: (maglev16S10L2 :: (maglev16S10L3 :: (maglev16S10L4 :: (maglev16S10L5 :: (maglev16S10L6 :: (maglev16S10L7 :: ([])))))))) maglev16_s10_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S10L1 (maglev16S10L2 :: (maglev16S10L3 :: (maglev16S10L4 :: (maglev16S10L5 :: (maglev16S10L6 :: (maglev16S10L7 :: ([]))))))) maglev16_s10_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S10L2 (maglev16S10L3 :: (maglev16S10L4 :: (maglev16S10L5 :: (maglev16S10L6 :: (maglev16S10L7 :: ([])))))) maglev16_s10_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S10L3 (maglev16S10L4 :: (maglev16S10L5 :: (maglev16S10L6 :: (maglev16S10L7 :: ([]))))) maglev16_s10_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S10L4 (maglev16S10L5 :: (maglev16S10L6 :: (maglev16S10L7 :: ([])))) maglev16_s10_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S10L5 (maglev16S10L6 :: (maglev16S10L7 :: ([]))) maglev16_s10_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S10L6 (maglev16S10L7 :: ([])) maglev16_s10_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S10L7 ([]) maglev16_s10_l7_ok rfl))))))))

end Wave3KernelReplay
