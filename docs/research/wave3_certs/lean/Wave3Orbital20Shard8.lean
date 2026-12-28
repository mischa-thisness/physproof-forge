import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 8 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S8L0 : LeafBox := ⟨373554, 498073, 0, 249036, 1⟩
theorem orbital20_s8_l0_ok : checkLeaf orbital20Spec orbital20S8L0 false = true := rfl
def orbital20S8L1 : LeafBox := ⟨498073, 622591, (-996147 : Int), (-747111 : Int), 1⟩
theorem orbital20_s8_l1_ok : checkLeaf orbital20Spec orbital20S8L1 false = true := rfl
def orbital20S8L2 : LeafBox := ⟨622591, 747110, (-996147 : Int), (-747111 : Int), 2⟩
theorem orbital20_s8_l2_ok : checkLeaf orbital20Spec orbital20S8L2 false = true := rfl
def orbital20S8L3 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 249036, 373554, 1⟩
theorem orbital20_s8_l3_ok : checkLeaf orbital20Spec orbital20S8L3 false = true := rfl
def orbital20S8L4 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 373554, 498073, 1⟩
theorem orbital20_s8_l4_ok : checkLeaf orbital20Spec orbital20S8L4 false = true := rfl
def orbital20S8L5 : LeafBox := ⟨(-373556 : Int), (-249037 : Int), 622591, 747110, 1⟩
theorem orbital20_s8_l5_ok : checkLeaf orbital20Spec orbital20S8L5 false = true := rfl
def orbital20S8L6 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 747110, 871628, 1⟩
theorem orbital20_s8_l6_ok : checkLeaf orbital20Spec orbital20S8L6 false = true := rfl
def orbital20S8L7 : LeafBox := ⟨(-498074 : Int), (-373556 : Int), 871628, 996147, 1⟩
theorem orbital20_s8_l7_ok : checkLeaf orbital20Spec orbital20S8L7 false = true := rfl

theorem orbital20_shard_8_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard8Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S8L0 (orbital20S8L1 :: (orbital20S8L2 :: (orbital20S8L3 :: (orbital20S8L4 :: (orbital20S8L5 :: (orbital20S8L6 :: (orbital20S8L7 :: ([])))))))) orbital20_s8_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S8L1 (orbital20S8L2 :: (orbital20S8L3 :: (orbital20S8L4 :: (orbital20S8L5 :: (orbital20S8L6 :: (orbital20S8L7 :: ([]))))))) orbital20_s8_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S8L2 (orbital20S8L3 :: (orbital20S8L4 :: (orbital20S8L5 :: (orbital20S8L6 :: (orbital20S8L7 :: ([])))))) orbital20_s8_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S8L3 (orbital20S8L4 :: (orbital20S8L5 :: (orbital20S8L6 :: (orbital20S8L7 :: ([]))))) orbital20_s8_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S8L4 (orbital20S8L5 :: (orbital20S8L6 :: (orbital20S8L7 :: ([])))) orbital20_s8_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S8L5 (orbital20S8L6 :: (orbital20S8L7 :: ([]))) orbital20_s8_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S8L6 (orbital20S8L7 :: ([])) orbital20_s8_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S8L7 ([]) orbital20_s8_l7_ok rfl))))))))

end Wave3KernelReplay
