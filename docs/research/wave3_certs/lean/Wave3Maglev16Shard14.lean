import Wave3Maglev16Spec

/-! Wave 3 Maglev16 Shard 14 — Pure CIC_0 forward-invariance replay of 2 partition leaves for 16D Earnshaw-Repulsive MagLev. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def maglev16S14L0 : LeafBox := ⟨124518, 186777, (-62260 : Int), 0, 0⟩
theorem maglev16_s14_l0_ok : checkLeaf maglev16Spec maglev16S14L0 false = true := rfl
def maglev16S14L1 : LeafBox := ⟨186777, 249036, (-62260 : Int), 0, 1⟩
theorem maglev16_s14_l1_ok : checkLeaf maglev16Spec maglev16S14L1 false = true := rfl

theorem maglev16_shard_14_forward_invariant_ok : listAll (fun lf => checkLeaf maglev16Spec lf false) maglev16Shard14Leaves = true :=
  (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S14L0 (maglev16S14L1 :: ([])) maglev16_s14_l0_ok (listAll_cons (fun lf => checkLeaf maglev16Spec lf false) maglev16S14L1 ([]) maglev16_s14_l1_ok rfl))

end Wave3KernelReplay
