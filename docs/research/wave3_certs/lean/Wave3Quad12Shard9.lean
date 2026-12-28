import Wave3Quad12Spec

/-! Wave 3 Quad12 Shard 9 — Pure CIC_0 forward-invariance replay of 2 partition leaves for 12D Inverted-Hover Quadrotor. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def quad12S9L0 : LeafBox := ⟨124518, 186777, (-62260 : Int), 0, 0⟩
theorem quad12_s9_l0_ok : checkLeaf quad12Spec quad12S9L0 false = true := rfl
def quad12S9L1 : LeafBox := ⟨186777, 249036, (-62260 : Int), 0, 1⟩
theorem quad12_s9_l1_ok : checkLeaf quad12Spec quad12S9L1 false = true := rfl

theorem quad12_shard_9_forward_invariant_ok : listAll (fun lf => checkLeaf quad12Spec lf false) quad12Shard9Leaves = true :=
  (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S9L0 (quad12S9L1 :: ([])) quad12_s9_l0_ok (listAll_cons (fun lf => checkLeaf quad12Spec lf false) quad12S9L1 ([]) quad12_s9_l1_ok rfl))

end Wave3KernelReplay
