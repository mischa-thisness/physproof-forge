import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 12 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S12L0 : LeafBox := ⟨(-249037 : Int), (-186778 : Int), 0, 124518, 1⟩
theorem orbital20_s12_l0_ok : checkLeaf orbital20Spec orbital20S12L0 false = true := rfl
def orbital20S12L1 : LeafBox := ⟨(-186778 : Int), (-124519 : Int), 0, 124518, 0⟩
theorem orbital20_s12_l1_ok : checkLeaf orbital20Spec orbital20S12L1 false = true := rfl
def orbital20S12L2 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 435813, 498073, 1⟩
theorem orbital20_s12_l2_ok : checkLeaf orbital20Spec orbital20S12L2 false = true := rfl
def orbital20S12L3 : LeafBox := ⟨124518, 186777, (-498074 : Int), (-373556 : Int), 0⟩
theorem orbital20_s12_l3_ok : checkLeaf orbital20Spec orbital20S12L3 false = true := rfl
def orbital20S12L4 : LeafBox := ⟨124518, 186777, 0, 124518, 0⟩
theorem orbital20_s12_l4_ok : checkLeaf orbital20Spec orbital20S12L4 false = true := rfl
def orbital20S12L5 : LeafBox := ⟨186777, 249036, 0, 124518, 1⟩
theorem orbital20_s12_l5_ok : checkLeaf orbital20Spec orbital20S12L5 false = true := rfl
def orbital20S12L6 : LeafBox := ⟨249036, 373554, (-622593 : Int), (-560334 : Int), 1⟩
theorem orbital20_s12_l6_ok : checkLeaf orbital20Spec orbital20S12L6 false = true := rfl
def orbital20S12L7 : LeafBox := ⟨249036, 373554, (-560334 : Int), (-498074 : Int), 1⟩
theorem orbital20_s12_l7_ok : checkLeaf orbital20Spec orbital20S12L7 false = true := rfl

theorem orbital20_shard_12_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard12Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S12L0 (orbital20S12L1 :: (orbital20S12L2 :: (orbital20S12L3 :: (orbital20S12L4 :: (orbital20S12L5 :: (orbital20S12L6 :: (orbital20S12L7 :: ([])))))))) orbital20_s12_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S12L1 (orbital20S12L2 :: (orbital20S12L3 :: (orbital20S12L4 :: (orbital20S12L5 :: (orbital20S12L6 :: (orbital20S12L7 :: ([]))))))) orbital20_s12_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S12L2 (orbital20S12L3 :: (orbital20S12L4 :: (orbital20S12L5 :: (orbital20S12L6 :: (orbital20S12L7 :: ([])))))) orbital20_s12_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S12L3 (orbital20S12L4 :: (orbital20S12L5 :: (orbital20S12L6 :: (orbital20S12L7 :: ([]))))) orbital20_s12_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S12L4 (orbital20S12L5 :: (orbital20S12L6 :: (orbital20S12L7 :: ([])))) orbital20_s12_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S12L5 (orbital20S12L6 :: (orbital20S12L7 :: ([]))) orbital20_s12_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S12L6 (orbital20S12L7 :: ([])) orbital20_s12_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S12L7 ([]) orbital20_s12_l7_ok rfl))))))))

end Wave3KernelReplay
