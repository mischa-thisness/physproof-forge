import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 2 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S2L0 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-747111 : Int), (-498074 : Int), 1⟩
theorem orbital20_s2_l0_ok : checkLeaf orbital20Spec orbital20S2L0 false = true := rfl
def orbital20S2L1 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-498074 : Int), (-249037 : Int), 1⟩
theorem orbital20_s2_l1_ok : checkLeaf orbital20Spec orbital20S2L1 false = true := rfl
def orbital20S2L2 : LeafBox := ⟨(-249037 : Int), 0, (-996147 : Int), (-747111 : Int), 1⟩
theorem orbital20_s2_l2_ok : checkLeaf orbital20Spec orbital20S2L2 false = true := rfl
def orbital20S2L3 : LeafBox := ⟨(-249037 : Int), 0, (-747111 : Int), (-498074 : Int), 1⟩
theorem orbital20_s2_l3_ok : checkLeaf orbital20Spec orbital20S2L3 false = true := rfl
def orbital20S2L4 : LeafBox := ⟨(-249037 : Int), 0, 498073, 747110, 1⟩
theorem orbital20_s2_l4_ok : checkLeaf orbital20Spec orbital20S2L4 false = true := rfl
def orbital20S2L5 : LeafBox := ⟨(-249037 : Int), 0, 747110, 996147, 1⟩
theorem orbital20_s2_l5_ok : checkLeaf orbital20Spec orbital20S2L5 false = true := rfl
def orbital20S2L6 : LeafBox := ⟨0, 249036, (-996147 : Int), (-747111 : Int), 1⟩
theorem orbital20_s2_l6_ok : checkLeaf orbital20Spec orbital20S2L6 false = true := rfl
def orbital20S2L7 : LeafBox := ⟨0, 249036, (-747111 : Int), (-498074 : Int), 1⟩
theorem orbital20_s2_l7_ok : checkLeaf orbital20Spec orbital20S2L7 false = true := rfl

theorem orbital20_shard_2_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard2Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S2L0 (orbital20S2L1 :: (orbital20S2L2 :: (orbital20S2L3 :: (orbital20S2L4 :: (orbital20S2L5 :: (orbital20S2L6 :: (orbital20S2L7 :: ([])))))))) orbital20_s2_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S2L1 (orbital20S2L2 :: (orbital20S2L3 :: (orbital20S2L4 :: (orbital20S2L5 :: (orbital20S2L6 :: (orbital20S2L7 :: ([]))))))) orbital20_s2_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S2L2 (orbital20S2L3 :: (orbital20S2L4 :: (orbital20S2L5 :: (orbital20S2L6 :: (orbital20S2L7 :: ([])))))) orbital20_s2_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S2L3 (orbital20S2L4 :: (orbital20S2L5 :: (orbital20S2L6 :: (orbital20S2L7 :: ([]))))) orbital20_s2_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S2L4 (orbital20S2L5 :: (orbital20S2L6 :: (orbital20S2L7 :: ([])))) orbital20_s2_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S2L5 (orbital20S2L6 :: (orbital20S2L7 :: ([]))) orbital20_s2_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S2L6 (orbital20S2L7 :: ([])) orbital20_s2_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S2L7 ([]) orbital20_s2_l7_ok rfl))))))))

end Wave3KernelReplay
