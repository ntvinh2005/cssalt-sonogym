"""Regression checks for V18's fixed-support translation and evidence gate."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v18 import components, match, relative_key, translations
from workflows.multi_anatomy.stage1_landmark_v18_evaluate import (
    evidence_gate, fixed_correct, measure, pair_truth, preservation_oracle,
)


class AbsoluteIdentity(unittest.TestCase):
    def test_exact_relative_class_preserves_per_cluster_offsets(self):
        left={0:2,1:3,2:4}
        self.assertEqual(relative_key(left),relative_key({0:3,1:4,2:5}))
        self.assertNotEqual(relative_key(left),relative_key({0:2,1:4,2:4}))
        self.assertNotEqual(relative_key(left),relative_key({0:2,1:3}))
        self.assertEqual([d for d,_ in translations(left)],[-1,0,1])

    def test_partial_is_explicit_and_conflicting_shifts_reject(self):
        plan={"minimum_common_support":.95,"minimum_common_levels":2}
        size={0:50,1:50,2:1}
        row=match({0:2,1:3,2:3},{0:3,1:4},size,plan)
        self.assertFalse(row["exact"])
        self.assertEqual(row["shift"],1)
        self.assertIsNone(match({0:2,1:3},{0:3,1:5},size,plan))
        self.assertIsNone(match({0:2,1:3},{0:3},size,plan))

    def test_disconnected_candidate_components(self):
        self.assertEqual(components([0,1,3,4],[(0,1),(1,2),(2,3)]),[[0,1],[3],[4]])

    def test_missing_fixed_correspondence_is_never_correct(self):
        pred={"semantic":np.array([3,0]),"side":np.array([-1,1])}
        ref={"part":np.array([3,0,3]),"side":np.array([-1,1,-1]),"owner":np.array([0,4,0])}
        val=fixed_correct(pred,ref,np.array([0,1,-1]),np.array([0,4]))
        np.testing.assert_array_equal(val,[True,True,False])

    def test_same_rep_preservation_has_own_physical_denominator(self):
        two=np.array([True,True])
        one=np.array([True,False])
        r=measure(one,two,two,two,one,two)
        self.assertEqual(r["vs_same"]["full"]["damaged"],1)
        self.assertEqual(r["vs_R0"]["full"]["damaged"],0)
        self.assertEqual(r["shared_vs_R0"],1)

    def test_pair_correctness_is_evaluated_only_on_common_support(self):
        counts={1:np.array([0,0,15,0,0,0]),2:np.array([0,0,0,15,0,0]),3:np.array([0,100,0,0,0,0])}
        maps={0:{1:2,2:3},1:{1:3,2:4,3:1}}
        p={"minimum_pair_truth_gap_points":10,"minimum_pair_winner_accuracy":.8}
        r=pair_truth({"left":0,"right":1,"common":[1,2]},maps,counts,p)
        self.assertEqual((r["winner"],r["common_qualified"]), (1,30))

    def test_gate_is_paired_and_fail_closed(self):
        plan={"minimum_evidence_anatomies":6,"minimum_anatomy_macro_accuracy":.7}
        c={"cohort":"D28","representation":"R2","support":"exact","shift":"all shifts","evidence":"C1",
           "paired_anatomies":6,"macro":.75,"paired_anatomy_95ci":[0,.25]}
        self.assertIsNone(evidence_gate([c],plan))
        c["paired_anatomy_95ci"]=[.01,.25]
        self.assertEqual(evidence_gate([c],plan),"C1")

    def test_preservation_oracle_rejects_lumbar_catastrophe(self):
        m={"fixed_full":100,"fixed_lumbar":30,"fixed_lumbar_den":100,"selected":0}
        scores={"1":{"lumbar":19,"vs_same":{"full":{"gained":20,"preserved":100}}},
                "2":{"lumbar":35,"vs_same":{"full":{"gained":5,"preserved":99}}}}
        p={"minimum_preservation":.99,"catastrophe_threshold":.2}
        row={"arms":{"R2":{"metrics":m,"candidate_metrics":scores}}}
        self.assertEqual(preservation_oracle([row],"R2",p)["O6_full"],104)


if __name__=="__main__":
    unittest.main()
