import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 12 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S12L0 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), 0, 124518, 1⟩
theorem maglev16_s12_l0_ok : checkLeaf maglev16Spec maglev16S12L0 false = true := rfl
def maglev16S12L1 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), 0, 124518, 0⟩
theorem maglev16_s12_l1_ok : checkLeaf maglev16Spec maglev16S12L1 false = true := rfl
def maglev16S12L2 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 435813, 498073, 1⟩
theorem maglev16_s12_l2_ok : checkLeaf maglev16Spec maglev16S12L2 false = true := rfl
def maglev16S12L3 : LeafBox := ⟨124518, 186777, (-498074 : Int), (-373556 : Int), 0⟩
theorem maglev16_s12_l3_ok : checkLeaf maglev16Spec maglev16S12L3 false = true := rfl
def maglev16S12L4 : LeafBox := ⟨124518, 186777, 0, 124518, 0⟩
theorem maglev16_s12_l4_ok : checkLeaf maglev16Spec maglev16S12L4 false = true := rfl
def maglev16S12L5 : LeafBox := ⟨186777, 249036, 0, 124518, 1⟩
theorem maglev16_s12_l5_ok : checkLeaf maglev16Spec maglev16S12L5 false = true := rfl
def maglev16S12L6 : LeafBox := ⟨249036, 373554, (-622593 : Int), (-560334 : Int), 1⟩
theorem maglev16_s12_l6_ok : checkLeaf maglev16Spec maglev16S12L6 false = true := rfl
def maglev16S12L7 : LeafBox := ⟨249036, 373554, (-560334 : Int), (-498074 : Int), 1⟩
theorem maglev16_s12_l7_ok : checkLeaf maglev16Spec maglev16S12L7 false = true := rfl

theorem maglev16_shard_12_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard12Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S12L0 (maglev16S12L1 :: (maglev16S12L2 :: (maglev16S12L3 :: (maglev16S12L4 :: (maglev16S12L5 :: (maglev16S12L6 :: (maglev16S12L7 :: ([])))))))) maglev16_s12_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S12L1 (maglev16S12L2 :: (maglev16S12L3 :: (maglev16S12L4 :: (maglev16S12L5 :: (maglev16S12L6 :: (maglev16S12L7 :: ([]))))))) maglev16_s12_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S12L2 (maglev16S12L3 :: (maglev16S12L4 :: (maglev16S12L5 :: (maglev16S12L6 :: (maglev16S12L7 :: ([])))))) maglev16_s12_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S12L3 (maglev16S12L4 :: (maglev16S12L5 :: (maglev16S12L6 :: (maglev16S12L7 :: ([]))))) maglev16_s12_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S12L4 (maglev16S12L5 :: (maglev16S12L6 :: (maglev16S12L7 :: ([])))) maglev16_s12_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S12L5 (maglev16S12L6 :: (maglev16S12L7 :: ([]))) maglev16_s12_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S12L6 (maglev16S12L7 :: ([])) maglev16_s12_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S12L7 ([]) maglev16_s12_l7_ok rfl))))))))

end Wave3KernelReplay
