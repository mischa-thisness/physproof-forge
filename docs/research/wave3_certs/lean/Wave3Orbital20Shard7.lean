import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 7 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S7L0 : LeafBox := ⟨0, 124518, 0, 249036, 0⟩
theorem orbital20_s7_l0_ok : checkLeaf orbital20Spec orbital20S7L0 false = true := rfl
def orbital20S7L1 : LeafBox := ⟨0, 249036, 373554, 498073, 1⟩
theorem orbital20_s7_l1_ok : checkLeaf orbital20Spec orbital20S7L1 false = true := rfl
def orbital20S7L2 : LeafBox := ⟨249036, 373554, (-996147 : Int), (-747111 : Int), 1⟩
theorem orbital20_s7_l2_ok : checkLeaf orbital20Spec orbital20S7L2 false = true := rfl
def orbital20S7L3 : LeafBox := ⟨373554, 498073, (-747111 : Int), (-498074 : Int), 1⟩
theorem orbital20_s7_l3_ok : checkLeaf orbital20Spec orbital20S7L3 false = true := rfl
def orbital20S7L4 : LeafBox := ⟨373554, 498073, (-498074 : Int), (-249037 : Int), 1⟩
theorem orbital20_s7_l4_ok : checkLeaf orbital20Spec orbital20S7L4 false = true := rfl
def orbital20S7L5 : LeafBox := ⟨249036, 373554, (-249037 : Int), 0, 1⟩
theorem orbital20_s7_l5_ok : checkLeaf orbital20Spec orbital20S7L5 false = true := rfl
def orbital20S7L6 : LeafBox := ⟨373554, 498073, (-249037 : Int), 0, 1⟩
theorem orbital20_s7_l6_ok : checkLeaf orbital20Spec orbital20S7L6 false = true := rfl
def orbital20S7L7 : LeafBox := ⟨249036, 373554, 0, 249036, 1⟩
theorem orbital20_s7_l7_ok : checkLeaf orbital20Spec orbital20S7L7 false = true := rfl

theorem orbital20_shard_7_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard7Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S7L0 (orbital20S7L1 :: (orbital20S7L2 :: (orbital20S7L3 :: (orbital20S7L4 :: (orbital20S7L5 :: (orbital20S7L6 :: (orbital20S7L7 :: ([])))))))) orbital20_s7_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S7L1 (orbital20S7L2 :: (orbital20S7L3 :: (orbital20S7L4 :: (orbital20S7L5 :: (orbital20S7L6 :: (orbital20S7L7 :: ([]))))))) orbital20_s7_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S7L2 (orbital20S7L3 :: (orbital20S7L4 :: (orbital20S7L5 :: (orbital20S7L6 :: (orbital20S7L7 :: ([])))))) orbital20_s7_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S7L3 (orbital20S7L4 :: (orbital20S7L5 :: (orbital20S7L6 :: (orbital20S7L7 :: ([]))))) orbital20_s7_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S7L4 (orbital20S7L5 :: (orbital20S7L6 :: (orbital20S7L7 :: ([])))) orbital20_s7_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S7L5 (orbital20S7L6 :: (orbital20S7L7 :: ([]))) orbital20_s7_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S7L6 (orbital20S7L7 :: ([])) orbital20_s7_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S7L7 ([]) orbital20_s7_l7_ok rfl))))))))

end Wave3KernelReplay
