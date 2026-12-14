"""Check P2 branch reconstruction and the bounded replacement safeguard."""

import unittest

from workflows.multi_anatomy.stage1_landmark_v28_decisions import checks, eligible, pick
from workflows.multi_anatomy.stage1_landmark_v28_evidence import Evidence, level_map, replacement
from workflows.multi_anatomy.stage1_landmark_v28_evaluate import select_best


class DecisionAudit(unittest.TestCase):
    def case(self):
        return {"identity":1,"completed":{0:4,1:5},"score":2.,"filled":0,"removed":0,"reassigned":10,
                "provenance":[{"family":"H2"},{"family":"V27"}],
                "comparison":{"anchor_gains":[],"mean_edge_probability_change":.1,"shared_edges":4}}

    def test_different_caudal_group_is_unavailable(self):
        case=self.case()
        trace=checks(case,{0:5,1:4},1,1.,.2,1.,.5,100)
        self.assertEqual(trace["anchor_status"],"different caudal group")
        self.assertIsNone(trace["conditions"]["absolute_anchor"])
        self.assertEqual(trace["failed_applicable"],["absolute_anchor"])
        self.assertFalse(eligible(trace))
        self.assertTrue(eligible(trace,"absolute_anchor"))
        self.assertEqual(pick([case],[trace],"absolute_anchor"),1)

    def test_fill_only_needs_positive_S2(self):
        case=self.case()
        case.update(filled=10,reassigned=0)
        t=checks(case,{0:4},0,1.,None,1.,.5,100)
        self.assertTrue(t["fill_only"])
        self.assertTrue(eligible(t))
        self.assertEqual(t["failed_applicable"],[])

    def test_policy_requires_affirmative_evidence_and_unremoved_support(self):
        top={"identity":1,"score":2}
        before={"identity":0,"score":1}
        evidence={"jaccard":1.,"removed_points":0,"minimum_landmark_margin":.25,
                   "relative":0.,"without_strongest":0.,"lane_stress":{}, "witnesses":4}
        config={"support_jaccard":.95,"landmark_min_margin":.25,"min_edge_witnesses":3}
        self.assertTrue(replacement(top,before,evidence,config)["accepted"])
        self.assertFalse(replacement(top,before,{**evidence,"minimum_landmark_margin":None},config)["accepted"])
        self.assertFalse(replacement(top,before,{**evidence,"removed_points":1},config)["accepted"])
        self.assertFalse(replacement(top,before,{**evidence,"lane_stress":{1:None}},config)["accepted"])

    def test_reference_tie_preserves_actual_choice(self):
        self.assertEqual(select_best([0,2,7],{0:17,2:21,7:21},7),7)

    def test_uniform_shift_keeps_relative_score_even_with_model_C(self):
        nodes=[{"id":i,"lanes":[0,1],"point_count":5,"track":"SAP-L","quantiles":[[0],[1],[2],[3]]}
               for i in range(4)]
        model=Evidence(nodes,[(0,1),(1,2),(2,3),(0,3)],[[0,0,0,0,1,0,0,0,0]]*4,
                       {"hypotheses":[{"family_weights":{"0":1},"weight":.4}]},4.,
                       {"min_edge_witnesses":3,"small_cluster_vertices":6})
        z=level_map({"completed":{str(i):4 for i in range(4)}})
        result=model.compare({i:5 for i in z},z)
        self.assertEqual(result["relative"],0)
        self.assertEqual(result["without_strongest"],0)
        self.assertEqual(result["landmark"],1.)
        self.assertEqual(result["removed_points"],0)


if __name__=="__main__":
    unittest.main()
