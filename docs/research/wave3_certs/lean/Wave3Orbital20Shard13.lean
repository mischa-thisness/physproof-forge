import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 13 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S13L0 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), (-62260 : Int), 0, 1⟩
theorem orbital20_s13_l0_ok : checkLeaf orbital20Spec orbital20S13L0 false = true := rfl
def orbital20S13L1 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), (-62260 : Int), 0, 0⟩
theorem orbital20_s13_l1_ok : checkLeaf orbital20Spec orbital20S13L1 false = true := rfl
def orbital20S13L2 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), 373554, 435813, 1⟩
theorem orbital20_s13_l2_ok : checkLeaf orbital20Spec orbital20S13L2 false = true := rfl
def orbital20S13L3 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), 373554, 435813, 0⟩
theorem orbital20_s13_l3_ok : checkLeaf orbital20Spec orbital20S13L3 false = true := rfl
def orbital20S13L4 : LeafBox := ⟨186777, 249036, (-498074 : Int), (-435815 : Int), 1⟩
theorem orbital20_s13_l4_ok : checkLeaf orbital20Spec orbital20S13L4 false = true := rfl
def orbital20S13L5 : LeafBox := ⟨186777, 249036, (-435815 : Int), (-373556 : Int), 1⟩
theorem orbital20_s13_l5_ok : checkLeaf orbital20Spec orbital20S13L5 false = true := rfl
def orbital20S13L6 : LeafBox := ⟨124518, 186777, (-124519 : Int), (-62260 : Int), 0⟩
theorem orbital20_s13_l6_ok : checkLeaf orbital20Spec orbital20S13L6 false = true := rfl
def orbital20S13L7 : LeafBox := ⟨186777, 249036, (-124519 : Int), (-62260 : Int), 1⟩
theorem orbital20_s13_l7_ok : checkLeaf orbital20Spec orbital20S13L7 false = true := rfl

theorem orbital20_shard_13_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard13Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S13L0 (orbital20S13L1 :: (orbital20S13L2 :: (orbital20S13L3 :: (orbital20S13L4 :: (orbital20S13L5 :: (orbital20S13L6 :: (orbital20S13L7 :: ([])))))))) orbital20_s13_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S13L1 (orbital20S13L2 :: (orbital20S13L3 :: (orbital20S13L4 :: (orbital20S13L5 :: (orbital20S13L6 :: (orbital20S13L7 :: ([]))))))) orbital20_s13_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S13L2 (orbital20S13L3 :: (orbital20S13L4 :: (orbital20S13L5 :: (orbital20S13L6 :: (orbital20S13L7 :: ([])))))) orbital20_s13_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S13L3 (orbital20S13L4 :: (orbital20S13L5 :: (orbital20S13L6 :: (orbital20S13L7 :: ([]))))) orbital20_s13_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S13L4 (orbital20S13L5 :: (orbital20S13L6 :: (orbital20S13L7 :: ([])))) orbital20_s13_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S13L5 (orbital20S13L6 :: (orbital20S13L7 :: ([]))) orbital20_s13_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S13L6 (orbital20S13L7 :: ([])) orbital20_s13_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S13L7 ([]) orbital20_s13_l7_ok rfl))))))))

end Wave3KernelReplay
