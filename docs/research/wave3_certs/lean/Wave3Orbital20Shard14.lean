import Wave3Orbital20Spec

/-! Wave 3 Orbital20 Shard 14 — Pure CIC_0 forward-invariance replay of 2 partition leaves for 20D L1/L2 Halo-Orbit. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def orbital20S14L0 : LeafBox := ⟨124518, 186777, (-62260 : Int), 0, 0⟩
theorem orbital20_s14_l0_ok : checkLeaf orbital20Spec orbital20S14L0 false = true := rfl
def orbital20S14L1 : LeafBox := ⟨186777, 249036, (-62260 : Int), 0, 1⟩
theorem orbital20_s14_l1_ok : checkLeaf orbital20Spec orbital20S14L1 false = true := rfl

theorem orbital20_shard_14_forward_invariant_ok : listAll (fun lf => checkLeaf orbital20Spec lf false) orbital20Shard14Leaves = true :=
  (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S14L0 (orbital20S14L1 :: ([])) orbital20_s14_l0_ok (listAll_cons (fun lf => checkLeaf orbital20Spec lf false) orbital20S14L1 ([]) orbital20_s14_l1_ok rfl))

end Wave3KernelReplay
