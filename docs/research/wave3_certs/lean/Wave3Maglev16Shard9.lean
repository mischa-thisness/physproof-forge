import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 9 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S9L0 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), (-249037 : Int), (-124519 : Int), 1⟩
theorem maglev16_s9_l0_ok : checkLeaf maglev16Spec maglev16S9L0 false = true := rfl
def maglev16S9L1 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 124518, 249036, 0⟩
theorem maglev16_s9_l1_ok : checkLeaf maglev16Spec maglev16S9L1 false = true := rfl
def maglev16S9L2 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 249036, 373554, 0⟩
theorem maglev16_s9_l2_ok : checkLeaf maglev16Spec maglev16S9L2 false = true := rfl
def maglev16S9L3 : LeafBox := ⟨(-124519 : Int), 0, 249036, 373554, 0⟩
theorem maglev16_s9_l3_ok : checkLeaf maglev16Spec maglev16S9L3 false = true := rfl
def maglev16S9L4 : LeafBox := ⟨(-124519 : Int), 0, 373554, 498073, 1⟩
theorem maglev16_s9_l4_ok : checkLeaf maglev16Spec maglev16S9L4 false = true := rfl
def maglev16S9L5 : LeafBox := ⟨0, 124518, (-498074 : Int), (-373556 : Int), 1⟩
theorem maglev16_s9_l5_ok : checkLeaf maglev16Spec maglev16S9L5 false = true := rfl
def maglev16S9L6 : LeafBox := ⟨0, 124518, (-373556 : Int), (-249037 : Int), 0⟩
theorem maglev16_s9_l6_ok : checkLeaf maglev16Spec maglev16S9L6 false = true := rfl
def maglev16S9L7 : LeafBox := ⟨124518, 249036, (-373556 : Int), (-249037 : Int), 0⟩
theorem maglev16_s9_l7_ok : checkLeaf maglev16Spec maglev16S9L7 false = true := rfl

theorem maglev16_shard_9_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard9Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S9L0 (maglev16S9L1 :: (maglev16S9L2 :: (maglev16S9L3 :: (maglev16S9L4 :: (maglev16S9L5 :: (maglev16S9L6 :: (maglev16S9L7 :: ([])))))))) maglev16_s9_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S9L1 (maglev16S9L2 :: (maglev16S9L3 :: (maglev16S9L4 :: (maglev16S9L5 :: (maglev16S9L6 :: (maglev16S9L7 :: ([]))))))) maglev16_s9_l1_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S9L2 (maglev16S9L3 :: (maglev16S9L4 :: (maglev16S9L5 :: (maglev16S9L6 :: (maglev16S9L7 :: ([])))))) maglev16_s9_l2_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S9L3 (maglev16S9L4 :: (maglev16S9L5 :: (maglev16S9L6 :: (maglev16S9L7 :: ([]))))) maglev16_s9_l3_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S9L4 (maglev16S9L5 :: (maglev16S9L6 :: (maglev16S9L7 :: ([])))) maglev16_s9_l4_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S9L5 (maglev16S9L6 :: (maglev16S9L7 :: ([]))) maglev16_s9_l5_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S9L6 (maglev16S9L7 :: ([])) maglev16_s9_l6_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S9L7 ([]) maglev16_s9_l7_ok rfl))))))))

end Wave3KernelReplay
