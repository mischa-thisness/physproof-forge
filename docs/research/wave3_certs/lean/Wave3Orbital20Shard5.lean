import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 5 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S5L0 : LeafBox := ⟨747110, 996147, 0, 249036, 2⟩
theorem orbital20_s5_l0_ok : checkLeaf orbital20Spec orbital20S5L0 false = true := rfl
def orbital20S5L1 : LeafBox := ⟨747110, 996147, 249036, 498073, 2⟩
theorem orbital20_s5_l1_ok : checkLeaf orbital20Spec orbital20S5L1 false = true := rfl
def orbital20S5L2 : LeafBox := ⟨747110, 996147, 498073, 747110, 2⟩
theorem orbital20_s5_l2_ok : checkLeaf orbital20Spec orbital20S5L2 false = true := rfl
def orbital20S5L3 : LeafBox := ⟨747110, 996147, 747110, 996147, 2⟩
theorem orbital20_s5_l3_ok : checkLeaf orbital20Spec orbital20S5L3 false = true := rfl
def orbital20S5L4 : LeafBox := ⟨(-747111 : Int), (-622593 : Int), 747110, 996147, 2⟩
theorem orbital20_s5_l4_ok : checkLeaf orbital20Spec orbital20S5L4 false = true := rfl
def orbital20S5L5 : LeafBox := ⟨(-622593 : Int), (-498074 : Int), 747110, 996147, 1⟩
theorem orbital20_s5_l5_ok : checkLeaf orbital20Spec orbital20S5L5 false = true := rfl
def orbital20S5L6 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), (-249037 : Int), 0, 1⟩
theorem orbital20_s5_l6_ok : checkLeaf orbital20Spec orbital20S5L6 false = true := rfl
def orbital20S5L7 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), (-249037 : Int), 0, 1⟩
theorem orbital20_s5_l7_ok : checkLeaf orbital20Spec orbital20S5L7 false = true := rfl

theorem orbital20_shard_5_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard5Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S5L0 (orbital20S5L1 :: (orbital20S5L2 :: (orbital20S5L3 :: (orbital20S5L4 :: (orbital20S5L5 :: (orbital20S5L6 :: (orbital20S5L7 :: ([])))))))) orbital20_s5_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S5L1 (orbital20S5L2 :: (orbital20S5L3 :: (orbital20S5L4 :: (orbital20S5L5 :: (orbital20S5L6 :: (orbital20S5L7 :: ([]))))))) orbital20_s5_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S5L2 (orbital20S5L3 :: (orbital20S5L4 :: (orbital20S5L5 :: (orbital20S5L6 :: (orbital20S5L7 :: ([])))))) orbital20_s5_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S5L3 (orbital20S5L4 :: (orbital20S5L5 :: (orbital20S5L6 :: (orbital20S5L7 :: ([]))))) orbital20_s5_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S5L4 (orbital20S5L5 :: (orbital20S5L6 :: (orbital20S5L7 :: ([])))) orbital20_s5_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S5L5 (orbital20S5L6 :: (orbital20S5L7 :: ([]))) orbital20_s5_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S5L6 (orbital20S5L7 :: ([])) orbital20_s5_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S5L7 ([]) orbital20_s5_l7_ok rfl))))))))

end Wave3KernelReplay
