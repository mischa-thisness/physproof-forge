import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 11 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S11L0 : LeafBox := ⟨373554, 498073, (-996147 : Int), (-871629 : Int), 1⟩
theorem orbital20_s11_l0_ok : checkLeaf orbital20Spec orbital20S11L0 false = true := rfl
def orbital20S11L1 : LeafBox := ⟨373554, 498073, (-871629 : Int), (-747111 : Int), 1⟩
theorem orbital20_s11_l1_ok : checkLeaf orbital20Spec orbital20S11L1 false = true := rfl
def orbital20S11L2 : LeafBox := ⟨249036, 373554, (-747111 : Int), (-622593 : Int), 1⟩
theorem orbital20_s11_l2_ok : checkLeaf orbital20Spec orbital20S11L2 false = true := rfl
def orbital20S11L3 : LeafBox := ⟨249036, 373554, (-498074 : Int), (-373556 : Int), 1⟩
theorem orbital20_s11_l3_ok : checkLeaf orbital20Spec orbital20S11L3 false = true := rfl
def orbital20S11L4 : LeafBox := ⟨249036, 373554, (-373556 : Int), (-249037 : Int), 1⟩
theorem orbital20_s11_l4_ok : checkLeaf orbital20Spec orbital20S11L4 false = true := rfl
def orbital20S11L5 : LeafBox := ⟨(-373556 : Int), (-311297 : Int), 498073, 622591, 1⟩
theorem orbital20_s11_l5_ok : checkLeaf orbital20Spec orbital20S11L5 false = true := rfl
def orbital20S11L6 : LeafBox := ⟨(-311297 : Int), (-249037 : Int), 498073, 622591, 1⟩
theorem orbital20_s11_l6_ok : checkLeaf orbital20Spec orbital20S11L6 false = true := rfl
def orbital20S11L7 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), (-124519 : Int), (-62260 : Int), 1⟩
theorem orbital20_s11_l7_ok : checkLeaf orbital20Spec orbital20S11L7 false = true := rfl

theorem orbital20_shard_11_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard11Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S11L0 (orbital20S11L1 :: (orbital20S11L2 :: (orbital20S11L3 :: (orbital20S11L4 :: (orbital20S11L5 :: (orbital20S11L6 :: (orbital20S11L7 :: ([])))))))) orbital20_s11_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S11L1 (orbital20S11L2 :: (orbital20S11L3 :: (orbital20S11L4 :: (orbital20S11L5 :: (orbital20S11L6 :: (orbital20S11L7 :: ([]))))))) orbital20_s11_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S11L2 (orbital20S11L3 :: (orbital20S11L4 :: (orbital20S11L5 :: (orbital20S11L6 :: (orbital20S11L7 :: ([])))))) orbital20_s11_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S11L3 (orbital20S11L4 :: (orbital20S11L5 :: (orbital20S11L6 :: (orbital20S11L7 :: ([]))))) orbital20_s11_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S11L4 (orbital20S11L5 :: (orbital20S11L6 :: (orbital20S11L7 :: ([])))) orbital20_s11_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S11L5 (orbital20S11L6 :: (orbital20S11L7 :: ([]))) orbital20_s11_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S11L6 (orbital20S11L7 :: ([])) orbital20_s11_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S11L7 ([]) orbital20_s11_l7_ok rfl))))))))

end Wave3KernelReplay
