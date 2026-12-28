import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 1 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S1L0 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem orbital20_s1_l0_ok : checkLeaf orbital20Spec orbital20S1L0 false = true := rfl
def orbital20S1L1 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-747111 : Int), (-498074 : Int), 2⟩
theorem orbital20_s1_l1_ok : checkLeaf orbital20Spec orbital20S1L1 false = true := rfl
def orbital20S1L2 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-498074 : Int), (-249037 : Int), 2⟩
theorem orbital20_s1_l2_ok : checkLeaf orbital20Spec orbital20S1L2 false = true := rfl
def orbital20S1L3 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), (-249037 : Int), 0, 1⟩
theorem orbital20_s1_l3_ok : checkLeaf orbital20Spec orbital20S1L3 false = true := rfl
def orbital20S1L4 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 0, 249036, 1⟩
theorem orbital20_s1_l4_ok : checkLeaf orbital20Spec orbital20S1L4 false = true := rfl
def orbital20S1L5 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 249036, 498073, 1⟩
theorem orbital20_s1_l5_ok : checkLeaf orbital20Spec orbital20S1L5 false = true := rfl
def orbital20S1L6 : LeafBox := ⟨(-747111 : Int), (-498074 : Int), 498073, 747110, 1⟩
theorem orbital20_s1_l6_ok : checkLeaf orbital20Spec orbital20S1L6 false = true := rfl
def orbital20S1L7 : LeafBox := ⟨(-498074 : Int), (-249037 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem orbital20_s1_l7_ok : checkLeaf orbital20Spec orbital20S1L7 false = true := rfl

theorem orbital20_shard_1_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard1Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S1L0 (orbital20S1L1 :: (orbital20S1L2 :: (orbital20S1L3 :: (orbital20S1L4 :: (orbital20S1L5 :: (orbital20S1L6 :: (orbital20S1L7 :: ([])))))))) orbital20_s1_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S1L1 (orbital20S1L2 :: (orbital20S1L3 :: (orbital20S1L4 :: (orbital20S1L5 :: (orbital20S1L6 :: (orbital20S1L7 :: ([]))))))) orbital20_s1_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S1L2 (orbital20S1L3 :: (orbital20S1L4 :: (orbital20S1L5 :: (orbital20S1L6 :: (orbital20S1L7 :: ([])))))) orbital20_s1_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S1L3 (orbital20S1L4 :: (orbital20S1L5 :: (orbital20S1L6 :: (orbital20S1L7 :: ([]))))) orbital20_s1_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S1L4 (orbital20S1L5 :: (orbital20S1L6 :: (orbital20S1L7 :: ([])))) orbital20_s1_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S1L5 (orbital20S1L6 :: (orbital20S1L7 :: ([]))) orbital20_s1_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S1L6 (orbital20S1L7 :: ([])) orbital20_s1_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S1L7 ([]) orbital20_s1_l7_ok rfl))))))))

end Wave3KernelReplay
