import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 10 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S10L0 : LeafBox := ⟨0, 124518, (-373556 : Int), (-249037 : Int), 0⟩
theorem orbital20_s10_l0_ok : checkLeaf orbital20Spec orbital20S10L0 false = true := rfl
def orbital20S10L1 : LeafBox := ⟨124518, 249036, (-373556 : Int), (-249037 : Int), 0⟩
theorem orbital20_s10_l1_ok : checkLeaf orbital20Spec orbital20S10L1 false = true := rfl
def orbital20S10L2 : LeafBox := ⟨0, 124518, (-249037 : Int), (-124519 : Int), 0⟩
theorem orbital20_s10_l2_ok : checkLeaf orbital20Spec orbital20S10L2 false = true := rfl
def orbital20S10L3 : LeafBox := ⟨124518, 249036, (-249037 : Int), (-124519 : Int), 0⟩
theorem orbital20_s10_l3_ok : checkLeaf orbital20Spec orbital20S10L3 false = true := rfl
def orbital20S10L4 : LeafBox := ⟨0, 124518, (-124519 : Int), 0, 0⟩
theorem orbital20_s10_l4_ok : checkLeaf orbital20Spec orbital20S10L4 false = true := rfl
def orbital20S10L5 : LeafBox := ⟨124518, 249036, 124518, 249036, 1⟩
theorem orbital20_s10_l5_ok : checkLeaf orbital20Spec orbital20S10L5 false = true := rfl
def orbital20S10L6 : LeafBox := ⟨0, 124518, 249036, 373554, 1⟩
theorem orbital20_s10_l6_ok : checkLeaf orbital20Spec orbital20S10L6 false = true := rfl
def orbital20S10L7 : LeafBox := ⟨124518, 249036, 249036, 373554, 1⟩
theorem orbital20_s10_l7_ok : checkLeaf orbital20Spec orbital20S10L7 false = true := rfl

theorem orbital20_shard_10_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard10Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S10L0 (orbital20S10L1 :: (orbital20S10L2 :: (orbital20S10L3 :: (orbital20S10L4 :: (orbital20S10L5 :: (orbital20S10L6 :: (orbital20S10L7 :: ([])))))))) orbital20_s10_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S10L1 (orbital20S10L2 :: (orbital20S10L3 :: (orbital20S10L4 :: (orbital20S10L5 :: (orbital20S10L6 :: (orbital20S10L7 :: ([]))))))) orbital20_s10_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S10L2 (orbital20S10L3 :: (orbital20S10L4 :: (orbital20S10L5 :: (orbital20S10L6 :: (orbital20S10L7 :: ([])))))) orbital20_s10_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S10L3 (orbital20S10L4 :: (orbital20S10L5 :: (orbital20S10L6 :: (orbital20S10L7 :: ([]))))) orbital20_s10_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S10L4 (orbital20S10L5 :: (orbital20S10L6 :: (orbital20S10L7 :: ([])))) orbital20_s10_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S10L5 (orbital20S10L6 :: (orbital20S10L7 :: ([]))) orbital20_s10_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S10L6 (orbital20S10L7 :: ([])) orbital20_s10_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S10L7 ([]) orbital20_s10_l7_ok rfl))))))))

end Wave3KernelReplay
