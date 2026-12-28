import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 6 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S6L0 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 0, 249036, 1⟩
theorem orbital20_s6_l0_ok : checkLeaf orbital20Spec orbital20S6L0 false = true := rfl
def orbital20S6L1 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 0, 249036, 1⟩
theorem orbital20_s6_l1_ok : checkLeaf orbital20Spec orbital20S6L1 false = true := rfl
def orbital20S6L2 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 249036, 498073, 1⟩
theorem orbital20_s6_l2_ok : checkLeaf orbital20Spec orbital20S6L2 false = true := rfl
def orbital20S6L3 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 498073, 747110, 1⟩
theorem orbital20_s6_l3_ok : checkLeaf orbital20Spec orbital20S6L3 false = true := rfl
def orbital20S6L4 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 747110, 996147, 1⟩
theorem orbital20_s6_l4_ok : checkLeaf orbital20Spec orbital20S6L4 false = true := rfl
def orbital20S6L5 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), (-498074 : Int), (-249037 : Int), 1⟩
theorem orbital20_s6_l5_ok : checkLeaf orbital20Spec orbital20S6L5 false = true := rfl
def orbital20S6L6 : LeafBox := ⟨(-124519 : Int), 0, (-249037 : Int), 0, 0⟩
theorem orbital20_s6_l6_ok : checkLeaf orbital20Spec orbital20S6L6 false = true := rfl
def orbital20S6L7 : LeafBox := ⟨(-124519 : Int), 0, 0, 249036, 0⟩
theorem orbital20_s6_l7_ok : checkLeaf orbital20Spec orbital20S6L7 false = true := rfl

theorem orbital20_shard_6_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard6Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S6L0 (orbital20S6L1 :: (orbital20S6L2 :: (orbital20S6L3 :: (orbital20S6L4 :: (orbital20S6L5 :: (orbital20S6L6 :: (orbital20S6L7 :: ([])))))))) orbital20_s6_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S6L1 (orbital20S6L2 :: (orbital20S6L3 :: (orbital20S6L4 :: (orbital20S6L5 :: (orbital20S6L6 :: (orbital20S6L7 :: ([]))))))) orbital20_s6_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S6L2 (orbital20S6L3 :: (orbital20S6L4 :: (orbital20S6L5 :: (orbital20S6L6 :: (orbital20S6L7 :: ([])))))) orbital20_s6_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S6L3 (orbital20S6L4 :: (orbital20S6L5 :: (orbital20S6L6 :: (orbital20S6L7 :: ([]))))) orbital20_s6_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S6L4 (orbital20S6L5 :: (orbital20S6L6 :: (orbital20S6L7 :: ([])))) orbital20_s6_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S6L5 (orbital20S6L6 :: (orbital20S6L7 :: ([]))) orbital20_s6_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S6L6 (orbital20S6L7 :: ([])) orbital20_s6_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S6L7 ([]) orbital20_s6_l7_ok rfl))))))))

end Wave3KernelReplay
