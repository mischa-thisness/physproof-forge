import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 0 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S0L0 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-996147 : Int), (-747111 : Int), 2⟩
theorem orbital20_s0_l0_ok : checkLeaf orbital20Spec orbital20S0L0 false = true := rfl
def orbital20S0L1 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-747111 : Int), (-498074 : Int), 2⟩
theorem orbital20_s0_l1_ok : checkLeaf orbital20Spec orbital20S0L1 false = true := rfl
def orbital20S0L2 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-498074 : Int), (-249037 : Int), 2⟩
theorem orbital20_s0_l2_ok : checkLeaf orbital20Spec orbital20S0L2 false = true := rfl
def orbital20S0L3 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), (-249037 : Int), 0, 2⟩
theorem orbital20_s0_l3_ok : checkLeaf orbital20Spec orbital20S0L3 false = true := rfl
def orbital20S0L4 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 0, 249036, 2⟩
theorem orbital20_s0_l4_ok : checkLeaf orbital20Spec orbital20S0L4 false = true := rfl
def orbital20S0L5 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 249036, 498073, 2⟩
theorem orbital20_s0_l5_ok : checkLeaf orbital20Spec orbital20S0L5 false = true := rfl
def orbital20S0L6 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 498073, 747110, 2⟩
theorem orbital20_s0_l6_ok : checkLeaf orbital20Spec orbital20S0L6 false = true := rfl
def orbital20S0L7 : LeafBox := ⟨(-996147 : Int), (-747111 : Int), 747110, 996147, 2⟩
theorem orbital20_s0_l7_ok : checkLeaf orbital20Spec orbital20S0L7 false = true := rfl

theorem orbital20_shard_0_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard0Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S0L0 (orbital20S0L1 :: (orbital20S0L2 :: (orbital20S0L3 :: (orbital20S0L4 :: (orbital20S0L5 :: (orbital20S0L6 :: (orbital20S0L7 :: ([])))))))) orbital20_s0_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S0L1 (orbital20S0L2 :: (orbital20S0L3 :: (orbital20S0L4 :: (orbital20S0L5 :: (orbital20S0L6 :: (orbital20S0L7 :: ([]))))))) orbital20_s0_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S0L2 (orbital20S0L3 :: (orbital20S0L4 :: (orbital20S0L5 :: (orbital20S0L6 :: (orbital20S0L7 :: ([])))))) orbital20_s0_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S0L3 (orbital20S0L4 :: (orbital20S0L5 :: (orbital20S0L6 :: (orbital20S0L7 :: ([]))))) orbital20_s0_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S0L4 (orbital20S0L5 :: (orbital20S0L6 :: (orbital20S0L7 :: ([])))) orbital20_s0_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S0L5 (orbital20S0L6 :: (orbital20S0L7 :: ([]))) orbital20_s0_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S0L6 (orbital20S0L7 :: ([])) orbital20_s0_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S0L7 ([]) orbital20_s0_l7_ok rfl))))))))

end Wave3KernelReplay
