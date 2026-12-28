import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 9 — Pure CIC_0 forward-invariance replay of 8 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S9L0 : LeafBox := ⟨(-124519 : Int), 0, (-498074 : Int), (-373556 : Int), 1⟩
theorem orbital20_s9_l0_ok : checkLeaf orbital20Spec orbital20S9L0 false = true := rfl
def orbital20S9L1 : LeafBox := ⟨(-124519 : Int), 0, (-373556 : Int), (-249037 : Int), 1⟩
theorem orbital20_s9_l1_ok : checkLeaf orbital20Spec orbital20S9L1 false = true := rfl
def orbital20S9L2 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), (-249037 : Int), (-124519 : Int), 1⟩
theorem orbital20_s9_l2_ok : checkLeaf orbital20Spec orbital20S9L2 false = true := rfl
def orbital20S9L3 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 124518, 249036, 0⟩
theorem orbital20_s9_l3_ok : checkLeaf orbital20Spec orbital20S9L3 false = true := rfl
def orbital20S9L4 : LeafBox := ⟨(-249037 : Int), (-124519 : Int), 249036, 373554, 0⟩
theorem orbital20_s9_l4_ok : checkLeaf orbital20Spec orbital20S9L4 false = true := rfl
def orbital20S9L5 : LeafBox := ⟨(-124519 : Int), 0, 249036, 373554, 0⟩
theorem orbital20_s9_l5_ok : checkLeaf orbital20Spec orbital20S9L5 false = true := rfl
def orbital20S9L6 : LeafBox := ⟨(-124519 : Int), 0, 373554, 498073, 1⟩
theorem orbital20_s9_l6_ok : checkLeaf orbital20Spec orbital20S9L6 false = true := rfl
def orbital20S9L7 : LeafBox := ⟨0, 124518, (-498074 : Int), (-373556 : Int), 1⟩
theorem orbital20_s9_l7_ok : checkLeaf orbital20Spec orbital20S9L7 false = true := rfl

theorem orbital20_shard_9_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard9Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S9L0 (orbital20S9L1 :: (orbital20S9L2 :: (orbital20S9L3 :: (orbital20S9L4 :: (orbital20S9L5 :: (orbital20S9L6 :: (orbital20S9L7 :: ([])))))))) orbital20_s9_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S9L1 (orbital20S9L2 :: (orbital20S9L3 :: (orbital20S9L4 :: (orbital20S9L5 :: (orbital20S9L6 :: (orbital20S9L7 :: ([]))))))) orbital20_s9_l1_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S9L2 (orbital20S9L3 :: (orbital20S9L4 :: (orbital20S9L5 :: (orbital20S9L6 :: (orbital20S9L7 :: ([])))))) orbital20_s9_l2_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S9L3 (orbital20S9L4 :: (orbital20S9L5 :: (orbital20S9L6 :: (orbital20S9L7 :: ([]))))) orbital20_s9_l3_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S9L4 (orbital20S9L5 :: (orbital20S9L6 :: (orbital20S9L7 :: ([])))) orbital20_s9_l4_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S9L5 (orbital20S9L6 :: (orbital20S9L7 :: ([]))) orbital20_s9_l5_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S9L6 (orbital20S9L7 :: ([])) orbital20_s9_l6_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S9L7 ([]) orbital20_s9_l7_ok rfl))))))))

end Wave3KernelReplay
